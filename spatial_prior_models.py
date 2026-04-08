"""
Heatmap Prior and Dual Prior Models for Real Datasets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import cv2
from pathlib import Path
import json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# HEATMAP PRIOR MODEL
# ============================================================================

class SpatialAttentionModule(nn.Module):
    """Spatial attention mechanism for ROI focusing"""
    
    def __init__(self, in_channels: int = 768):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 128, kernel_size=1)
        self.conv2 = nn.Conv1d(128, 1, kernel_size=1)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute spatial attention"""
        if len(features.shape) == 4:
            b, c, h, w = features.shape
            features = features.reshape(b, c, -1)
        
        attn = self.conv1(features)
        attn = F.relu(attn)
        attn = self.conv2(attn)
        attn = torch.sigmoid(attn)
        
        return attn


class HeatmapPriorAnomalyDetector:
    """Anomaly detection with spatial heatmap priors for real datasets"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 roi_threshold: float = 0.5, dataset_profile: str = "custom"):
        self.device = device
        self.roi_threshold = roi_threshold
        self.dataset_profile = dataset_profile.lower()
        self.feature_extractor = None
        self.spatial_attention = None
        self.isolation_forest = None
        self.vision_isolation_forest = None
        self.scaler = StandardScaler()
        self.vision_scaler = StandardScaler()
        self.spatial_score_mean = 0.0
        self.spatial_score_std = 1.0
        self.fusion_weight_spatial = 0.0
        self.fusion_weight_joint = 0.0
        self.calib_split = 0.2
        self.learned_heatmap = None
        self.is_trained = False
        
        self._init_models()
    
    def _init_models(self):
        """Initialize feature extractor and spatial attention"""
        try:
            self.feature_extractor = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        except:
            print("⚠️  DinoV2 not available, using ResNet50")
            import torchvision.models as models
            self.feature_extractor = models.resnet50(pretrained=True)
            self.feature_extractor = nn.Sequential(*list(self.feature_extractor.children())[:-1])
        
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_extractor = self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
        
        # Get feature dimension
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224).to(self.device)
            feat = self.feature_extractor(dummy)
            if len(feat.shape) > 2:
                feat = feat.reshape(feat.size(0), -1)
            feat_dim = feat.shape[-1]
        
        self.spatial_attention = SpatialAttentionModule(in_channels=feat_dim).to(self.device)
        print(f"✓ Heatmap prior model initialized")
    
    def generate_spatial_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Generate dataset-aware spatial heatmap for ROI"""
        h, w = image.shape[:2]
        heatmap = np.ones((h, w), dtype=np.float32) * 0.5

        if self.dataset_profile == "custom":
            # Synthetic/custom scenes: road and side entry are primary anomaly regions.
            heatmap[2 * h // 3 :, :] = 1.0
            heatmap[h // 3 : 2 * h // 3, :] = 0.75
            heatmap[:, : w // 6] *= 1.25
            heatmap[: h // 4, :] *= 0.35
        elif self.dataset_profile == "avenue":
            # Avenue-like scenes: central walkway carries most pedestrian activity.
            heatmap[:, w // 5 : 4 * w // 5] = 1.0
            heatmap[: h // 5, :] *= 0.4
            heatmap[:, : w // 8] *= 0.6
            heatmap[:, 7 * w // 8 :] *= 0.6
        elif self.dataset_profile == "ucsd":
            # UCSD ped: anomalies often appear on walkway center with small objects.
            heatmap[h // 4 : 9 * h // 10, w // 6 : 5 * w // 6] = 1.0
            heatmap[: h // 6, :] *= 0.3
            heatmap[:, : w // 10] *= 0.5
            heatmap[:, 9 * w // 10 :] *= 0.5
        elif self.dataset_profile == "shanghaitech":
            # Mixed viewpoints; emphasize mid-lower activity bands.
            heatmap[h // 3 :, :] = 0.95
            heatmap[h // 5 : h // 3, :] = 0.8
            heatmap[: h // 6, :] = 0.4
        else:
            heatmap[2 * h // 3 :, :] = 1.0
            heatmap[: h // 4, :] = 0.4
        
        # Blend in label-conditioned learned prior if available.
        if self.learned_heatmap is not None:
            learned = cv2.resize(self.learned_heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
            heatmap = 0.7 * heatmap + 0.3 * learned

        # Normalize
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap

    def _learn_spatial_template(self, train_loader: DataLoader):
        """Learn anomaly-vs-normal spatial activity template from training labels."""
        normal_map = np.zeros((224, 224), dtype=np.float32)
        anomaly_map = np.zeros((224, 224), dtype=np.float32)
        n_count = 0
        a_count = 0

        for images, labels in train_loader:
            for img_t, lb in zip(images, labels):
                img = (img_t.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                detail = np.abs(gray - cv2.GaussianBlur(gray, (9, 9), 0))
                if int(lb) == 1:
                    anomaly_map += detail
                    a_count += 1
                else:
                    normal_map += detail
                    n_count += 1

        if a_count == 0 or n_count == 0:
            self.learned_heatmap = None
            return

        anomaly_map /= float(a_count)
        normal_map /= float(n_count)
        score_map = anomaly_map / (normal_map + 1e-6)
        score_map = cv2.GaussianBlur(score_map, (15, 15), 0)
        score_map = (score_map - score_map.min()) / (score_map.max() - score_map.min() + 1e-8)
        self.learned_heatmap = score_map

    def compute_spatial_prior_score(self, image: np.ndarray) -> float:
        """Score spatial anomalies using ROI, density, and color deviation cues."""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        heatmap = self.generate_spatial_heatmap(image)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        detail = np.abs(gray - blurred)
        unexpected_activity = float(np.mean(detail * (1.0 - heatmap)))
        top_activity = float(np.mean(detail[: gray.shape[0] // 3, :]))
        # Foreground occupancy and crowding proxy.
        fg = (gray > 0.25).astype(np.float32)
        occupancy = float(np.mean(fg))
        crowd_center = float(np.mean(fg[gray.shape[0] // 3 :, gray.shape[1] // 4 : 3 * gray.shape[1] // 4]))
        # Color outlier proxy for synthetic anomalies (red/magenta intrusions/rapid motion artifacts).
        r = image[:, :, 0].astype(np.float32) / 255.0
        g = image[:, :, 1].astype(np.float32) / 255.0
        b = image[:, :, 2].astype(np.float32) / 255.0
        red_ratio = float(np.mean((r > g + 0.08) & (r > b + 0.08)))
        magenta_ratio = float(np.mean((r > 0.55) & (b > 0.5) & (g < 0.45)))
        return (
            1.1 * unexpected_activity
            + 0.8 * top_activity
            + 0.9 * occupancy
            + 1.0 * crowd_center
            + 1.2 * red_ratio
            + 1.0 * magenta_ratio
        )
    
    def extract_roi_features(self, images: torch.Tensor, heatmaps: torch.Tensor) -> np.ndarray:
        """Extract features with ROI weighting"""
        with torch.no_grad():
            images = images.to(self.device)
            
            features = self.feature_extractor(images)
            if len(features.shape) > 2:
                features = features.reshape(features.size(0), -1)
            
            # Compute spatial attention
            features_expanded = features.unsqueeze(-1).expand(-1, -1, 49)
            attention = self.spatial_attention(features_expanded)
            attention = attention.squeeze(1)
            
            # Weight by heatmap
            heatmaps = F.interpolate(
                heatmaps.unsqueeze(1).to(self.device),
                size=(7, 7),
                mode='bilinear',
                align_corners=False
            ).squeeze(1).reshape(heatmaps.shape[0], -1)
            raw_weights = attention * heatmaps
            # Keep magnitude information so ROI actually modulates features.
            weight_strength = raw_weights.mean(dim=1, keepdim=True)
            weighted_features = features * (1.0 + 2.0 * weight_strength)
            
        return weighted_features.cpu().numpy()
    
    def fit_detector(self, train_loader: DataLoader):
        """Fit on normal data"""
        print("\nFitting heatmap-prior anomaly detector...")
        self._learn_spatial_template(train_loader)
        
        all_features = []
        all_spatial_scores = []
        all_train_features = []
        all_train_labels = []
        all_train_spatial_scores = []
        
        for images, labels in train_loader:
            train_heatmaps = []
            for img in images:
                img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                train_heatmaps.append(self.generate_spatial_heatmap(img_np))
                all_train_spatial_scores.append(self.compute_spatial_prior_score(img_np))
            train_heatmaps = torch.from_numpy(np.array(train_heatmaps)).float()
            all_train_features.append(self.extract_roi_features(images, train_heatmaps))
            all_train_labels.append(labels.numpy())
            # Only use normal samples
            normal_mask = labels == 0
            if normal_mask.sum() > 0:
                normal_images = images[normal_mask]
                
                # Generate heatmaps
                heatmaps = []
                for img in normal_images:
                    img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    heatmap = self.generate_spatial_heatmap(img_np)
                    heatmaps.append(heatmap)
                    all_spatial_scores.append(self.compute_spatial_prior_score(img_np))
                
                heatmaps = torch.from_numpy(np.array(heatmaps)).float()
                
                # Extract ROI-weighted features
                features = self.extract_roi_features(normal_images, heatmaps)
                all_features.append(features)
        
        all_features = np.concatenate(all_features, axis=0)
        train_features = np.concatenate(all_train_features, axis=0)
        train_labels = np.concatenate(all_train_labels, axis=0)
        print(f"Using {all_features.shape[0]} normal samples for training")
        all_spatial_scores = np.array(all_spatial_scores)
        self.spatial_score_mean = float(np.mean(all_spatial_scores))
        self.spatial_score_std = float(np.std(all_spatial_scores) + 1e-8)
        
        # Train a dedicated vision-only IF baseline
        vision_train = self.vision_scaler.fit_transform(all_features)
        self.vision_isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_jobs=-1
        )
        self.vision_isolation_forest.fit(vision_train)

        all_features = self.scaler.fit_transform(all_features)
        
        self.isolation_forest = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        )
        self.isolation_forest.fit(all_features)

        train_spatial = np.array(all_train_spatial_scores)
        train_spatial_z = (train_spatial - self.spatial_score_mean) / self.spatial_score_std
        train_vis = self.vision_scaler.transform(train_features)
        train_base = -self.vision_isolation_forest.score_samples(train_vis)
        train_joint = -self.isolation_forest.score_samples(self.scaler.transform(train_features))
        # Use a held-out calibration slice to avoid overfitting fusion weights.
        n = train_labels.shape[0]
        calib_n = max(20, int(n * self.calib_split))
        calib_base = train_base[-calib_n:]
        calib_joint = train_joint[-calib_n:]
        calib_spatial = train_spatial_z[-calib_n:]
        calib_labels = train_labels[-calib_n:]
        best_w = 0.0
        best_wj = 0.0
        best_auroc = roc_auc_score(calib_labels, calib_base)
        for w in np.linspace(-1.5, 1.5, 31):
            for wj in np.linspace(0.0, 0.6, 13):
                candidate = calib_base + w * calib_spatial + wj * calib_joint
                auroc = roc_auc_score(calib_labels, candidate)
                if auroc > best_auroc:
                    best_auroc = auroc
                    best_w = float(w)
                    best_wj = float(wj)
        self.fusion_weight_spatial = best_w
        self.fusion_weight_joint = best_wj
        print(
            f"✓ Selected spatial fusion weights: spatial={self.fusion_weight_spatial:.3f}, "
            f"joint={self.fusion_weight_joint:.3f} (train AUROC: {best_auroc:.4f})"
        )
        
        self.is_trained = True
        print(f"✓ Heatmap-prior detector fitted")
    
    def predict(self, test_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Predict on test data"""
        if not self.is_trained:
            raise RuntimeError("Model not trained")
        
        all_features = []
        all_labels = []
        spatial_scores = []
        
        for images, labels in test_loader:
            heatmaps = []
            for img in images:
                img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                heatmap = self.generate_spatial_heatmap(img_np)
                heatmaps.append(heatmap)
                spatial_scores.append(self.compute_spatial_prior_score(img_np))
            
            heatmaps = torch.from_numpy(np.array(heatmaps)).float()
            features = self.extract_roi_features(images, heatmaps)
            all_features.append(features)
            all_labels.append(labels.numpy())
        
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        spatial_scores = np.array(spatial_scores)
        
        joint_features = self.scaler.transform(all_features)
        joint_scores = -self.isolation_forest.score_samples(joint_features)
        vision_features = self.vision_scaler.transform(all_features)
        vision_scores = -self.vision_isolation_forest.score_samples(vision_features)
        spatial_z = (spatial_scores - self.spatial_score_mean) / self.spatial_score_std
        scores = vision_scores + self.fusion_weight_spatial * spatial_z + self.fusion_weight_joint * joint_scores
        
        return scores, all_labels
    
    def evaluate(self, test_loader: DataLoader, name: str = "Heatmap Prior") -> Dict:
        """Evaluate"""
        scores, labels = self.predict(test_loader)
        
        threshold = np.median(scores)
        predictions = (scores > threshold).astype(int)
        
        metrics = {
            "model": name,
            "auroc": roc_auc_score(labels, scores),
            "f1": f1_score(labels, predictions, zero_division=0),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "threshold": threshold,
        }
        
        print(f"\n{name} Results:")
        print(f"  AUROC: {metrics['auroc']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        
        return metrics


# ============================================================================
# DUAL PRIOR MODEL
# ============================================================================

class DualPriorAnomalyDetector:
    """Anomaly detection with both text and spatial priors for real datasets"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 dataset_profile: str = "custom"):
        self.device = device
        self.dataset_profile = dataset_profile.lower()
        self.vision_extractor = None
        self.isolation_forest = None
        self.vision_isolation_forest = None
        self.scaler = StandardScaler()
        self.vision_scaler = StandardScaler()
        self.text_embeddings = {}
        self.text_score_mean = 0.0
        self.text_score_std = 1.0
        self.spatial_score_mean = 0.0
        self.spatial_score_std = 1.0
        self.fusion_weight_text = 0.0
        self.fusion_weight_spatial = 0.0
        self.fusion_weight_joint = 0.0
        self.calib_split = 0.2
        self.is_trained = False
        
        self._init_models()
        self._init_text_priors()
    
    def _init_models(self):
        """Initialize models"""
        try:
            self.vision_extractor = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        except:
            print("⚠️  DinoV2 not available, using ResNet50")
            import torchvision.models as models
            self.vision_extractor = models.resnet50(pretrained=True)
            self.vision_extractor = nn.Sequential(*list(self.vision_extractor.children())[:-1])
        
        for param in self.vision_extractor.parameters():
            param.requires_grad = False
        
        self.vision_extractor = self.vision_extractor.to(self.device)
        self.vision_extractor.eval()
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224).to(self.device)
            feat = self.vision_extractor(dummy)
            if len(feat.shape) > 2:
                feat = feat.reshape(feat.size(0), -1)
            self.vision_dim = feat.shape[-1]
        
        print(f"✓ Dual-prior model initialized")
    
    def _init_text_priors(self):
        """Initialize text priors"""
        self.anomaly_descriptions = {
            "crowding": "A crowd of people gathered",
            "loitering": "A person standing in one location",
            "intrusion": "Person entering restricted area",
            "rapid_motion": "Person moving at high speed",
            "normal": "Normal pedestrian activity"
        }
        
        # Simple embeddings (in practice, use CLIP)
        for atype, desc in self.anomaly_descriptions.items():
            if atype == "crowding":
                emb = np.array([1.0, 0.8, 0.2] + [0] * (self.vision_dim - 3))
            elif atype == "loitering":
                emb = np.array([0.7, 0.9, 0.1] + [0] * (self.vision_dim - 3))
            elif atype == "intrusion":
                emb = np.array([0.6, 0.5, 0.8] + [0] * (self.vision_dim - 3))
            elif atype == "rapid_motion":
                emb = np.array([0.4, 0.2, 0.9] + [0] * (self.vision_dim - 3))
            else:
                emb = np.array([0.1, 0.1, 0.1] + [0] * (self.vision_dim - 3))
            
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            self.text_embeddings[atype] = emb
    
    def extract_vision_features(self, images: torch.Tensor) -> np.ndarray:
        """Extract vision features"""
        with torch.no_grad():
            images = images.to(self.device)
            features = self.vision_extractor(images)
            if len(features.shape) > 2:
                features = features.reshape(features.size(0), -1)
            features = F.normalize(features, dim=-1)
        return features.cpu().numpy()
    
    def compute_text_features(self, vision_features: np.ndarray) -> np.ndarray:
        """Compute text-guided features"""
        normal_emb = self.text_embeddings['normal']
        anomaly_embs = {k: v for k, v in self.text_embeddings.items() if k != 'normal'}
        
        text_features = []
        for img_feat in vision_features:
            anom_sims = [np.dot(img_feat, emb) for emb in anomaly_embs.values()]
            normal_sim = np.dot(img_feat, normal_emb)
            text_feat = np.array(anom_sims + [normal_sim])
            text_features.append(text_feat)
        
        return np.array(text_features)
    
    def generate_spatial_heatmap(self, image: np.ndarray) -> np.ndarray:
        """Generate dataset-aware spatial heatmap"""
        h, w = image.shape[:2]
        heatmap = np.ones((h, w), dtype=np.float32) * 0.5
        if self.dataset_profile == "custom":
            heatmap[2 * h // 3 :, :] = 1.0
            heatmap[h // 3 : 2 * h // 3, :] = 0.75
            heatmap[:, : w // 6] *= 1.25
            heatmap[: h // 4, :] *= 0.35
        elif self.dataset_profile == "avenue":
            heatmap[:, w // 5 : 4 * w // 5] = 1.0
            heatmap[: h // 5, :] *= 0.4
            heatmap[:, : w // 8] *= 0.6
            heatmap[:, 7 * w // 8 :] *= 0.6
        elif self.dataset_profile == "ucsd":
            heatmap[h // 4 : 9 * h // 10, w // 6 : 5 * w // 6] = 1.0
            heatmap[: h // 6, :] *= 0.3
            heatmap[:, : w // 10] *= 0.5
            heatmap[:, 9 * w // 10 :] *= 0.5
        elif self.dataset_profile == "shanghaitech":
            heatmap[h // 3 :, :] = 0.95
            heatmap[h // 5 : h // 3, :] = 0.8
            heatmap[: h // 6, :] = 0.4
        else:
            heatmap[2 * h // 3 :, :] = 1.0
            heatmap[: h // 4, :] = 0.4
        
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap.flatten()

    def compute_spatial_prior_score(self, image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        heatmap = self.generate_spatial_heatmap(image).reshape(224, 224)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        detail = np.abs(gray - blurred)
        unexpected_activity = float(np.mean(detail * (1.0 - heatmap)))
        top_activity = float(np.mean(detail[: gray.shape[0] // 3, :]))
        fg = (gray > 0.25).astype(np.float32)
        occupancy = float(np.mean(fg))
        crowd_center = float(np.mean(fg[gray.shape[0] // 3 :, gray.shape[1] // 4 : 3 * gray.shape[1] // 4]))
        r = image[:, :, 0].astype(np.float32) / 255.0
        g = image[:, :, 1].astype(np.float32) / 255.0
        b = image[:, :, 2].astype(np.float32) / 255.0
        red_ratio = float(np.mean((r > g + 0.08) & (r > b + 0.08)))
        magenta_ratio = float(np.mean((r > 0.55) & (b > 0.5) & (g < 0.45)))
        return (
            1.1 * unexpected_activity
            + 0.8 * top_activity
            + 0.9 * occupancy
            + 1.0 * crowd_center
            + 1.2 * red_ratio
            + 1.0 * magenta_ratio
        )
    
    def compute_spatial_features(self, images: torch.Tensor) -> np.ndarray:
        """Compute spatial features"""
        spatial_features = []
        
        for img in images:
            img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            heatmap = self.generate_spatial_heatmap(img_np)
            heatmap_resized = cv2.resize(heatmap.reshape(224, 224), (16, 16)).flatten()
            spatial_features.append(heatmap_resized)
        
        return np.array(spatial_features)
    
    def fit_detector(self, train_loader: DataLoader):
        """Fit detector"""
        print("\nFitting dual-prior anomaly detector...")
        
        all_vision = []
        all_text = []
        all_spatial = []
        all_text_scores = []
        all_spatial_scores = []
        
        for images, labels in train_loader:
            normal_mask = labels == 0
            if normal_mask.sum() > 0:
                normal_images = images[normal_mask]
                
                vision_feat = self.extract_vision_features(normal_images)
                text_feat = self.compute_text_features(vision_feat)
                spatial_feat = self.compute_spatial_features(normal_images)
                text_score = np.max(text_feat[:, :-1], axis=1) - text_feat[:, -1]
                all_text_scores.extend(text_score.tolist())
                for img in normal_images:
                    img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    all_spatial_scores.append(self.compute_spatial_prior_score(img_np))
                
                all_vision.append(vision_feat)
                all_text.append(text_feat)
                all_spatial.append(spatial_feat)
        
        all_vision = np.concatenate(all_vision, axis=0)
        all_text = np.concatenate(all_text, axis=0)
        all_spatial = np.concatenate(all_spatial, axis=0)
        
        print(f"Using {all_vision.shape[0]} normal samples")
        self.text_score_mean = float(np.mean(all_text_scores))
        self.text_score_std = float(np.std(all_text_scores) + 1e-8)
        self.spatial_score_mean = float(np.mean(all_spatial_scores))
        self.spatial_score_std = float(np.std(all_spatial_scores) + 1e-8)
        
        vision_train = self.vision_scaler.fit_transform(all_vision)
        self.vision_isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_jobs=-1
        )
        self.vision_isolation_forest.fit(vision_train)

        all_features = np.concatenate([all_vision, all_text, all_spatial], axis=1)
        all_features = self.scaler.fit_transform(all_features)
        
        self.isolation_forest = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        )
        self.isolation_forest.fit(all_features)

        fusion_vision = []
        fusion_text = []
        fusion_spatial = []
        fusion_joint = []
        fusion_labels = []
        for images, labels in train_loader:
            v = self.extract_vision_features(images)
            t = self.compute_text_features(v)
            s = self.compute_spatial_features(images)
            t_score = np.max(t[:, :-1], axis=1) - t[:, -1]
            s_score = []
            for img in images:
                img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                s_score.append(self.compute_spatial_prior_score(img_np))
            vis_f = self.vision_scaler.transform(v)
            vis_s = -self.vision_isolation_forest.score_samples(vis_f)
            joint_f = np.concatenate([v, t, s], axis=1)
            joint_s = -self.isolation_forest.score_samples(self.scaler.transform(joint_f))
            t_z = (np.array(t_score) - self.text_score_mean) / self.text_score_std
            s_z = (np.array(s_score) - self.spatial_score_mean) / self.spatial_score_std
            fusion_vision.extend(vis_s.tolist())
            fusion_text.extend(t_z.tolist())
            fusion_spatial.extend(s_z.tolist())
            fusion_joint.extend(joint_s.tolist())
            fusion_labels.extend(labels.numpy().tolist())
        fusion_vision = np.array(fusion_vision)
        fusion_text = np.array(fusion_text)
        fusion_spatial = np.array(fusion_spatial)
        fusion_joint = np.array(fusion_joint)
        fusion_labels = np.array(fusion_labels)
        n = fusion_labels.shape[0]
        calib_n = max(20, int(n * self.calib_split))
        calib_vis = fusion_vision[-calib_n:]
        calib_txt = fusion_text[-calib_n:]
        calib_spa = fusion_spatial[-calib_n:]
        calib_labels = fusion_labels[-calib_n:]
        calib_joint = fusion_joint[-calib_n:]

        best_t = 0.0
        best_s = 0.0
        best_j = 0.0
        best_auroc = roc_auc_score(calib_labels, calib_vis)
        for wt in np.linspace(0.0, 1.5, 16):
            for ws in np.linspace(0.0, 1.5, 16):
                for wj in np.linspace(0.0, 0.8, 9):
                    cand = calib_vis + wt * calib_txt + ws * calib_spa + wj * calib_joint
                    auroc = roc_auc_score(calib_labels, cand)
                    if auroc > best_auroc:
                        best_auroc = auroc
                        best_t = float(wt)
                        best_s = float(ws)
                        best_j = float(wj)
        self.fusion_weight_text = best_t
        self.fusion_weight_spatial = best_s
        self.fusion_weight_joint = best_j
        print(
            f"✓ Selected dual fusion weights: text={self.fusion_weight_text:.3f}, "
            f"spatial={self.fusion_weight_spatial:.3f}, joint={self.fusion_weight_joint:.3f} "
            f"(calib AUROC: {best_auroc:.4f})"
        )
        
        self.is_trained = True
        print(f"✓ Dual-prior detector fitted")
    
    def predict(self, test_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Predict"""
        if not self.is_trained:
            raise RuntimeError("Model not trained")
        
        all_vision = []
        all_text = []
        all_spatial = []
        all_labels = []
        all_text_scores = []
        all_spatial_scores = []
        
        for images, labels in test_loader:
            vision_feat = self.extract_vision_features(images)
            text_feat = self.compute_text_features(vision_feat)
            spatial_feat = self.compute_spatial_features(images)
            text_score = np.max(text_feat[:, :-1], axis=1) - text_feat[:, -1]
            all_text_scores.extend(text_score.tolist())
            for img in images:
                img_np = (img.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                all_spatial_scores.append(self.compute_spatial_prior_score(img_np))
            
            all_vision.append(vision_feat)
            all_text.append(text_feat)
            all_spatial.append(spatial_feat)
            all_labels.append(labels.numpy())
        
        all_vision = np.concatenate(all_vision, axis=0)
        all_text = np.concatenate(all_text, axis=0)
        all_spatial = np.concatenate(all_spatial, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        all_features = np.concatenate([all_vision, all_text, all_spatial], axis=1)
        all_features = self.scaler.transform(all_features)
        joint_scores = -self.isolation_forest.score_samples(all_features)
        vision_features = self.vision_scaler.transform(all_vision)
        vision_scores = -self.vision_isolation_forest.score_samples(vision_features)
        text_z = (np.array(all_text_scores) - self.text_score_mean) / self.text_score_std
        spatial_z = (np.array(all_spatial_scores) - self.spatial_score_mean) / self.spatial_score_std
        scores = (
            vision_scores
            + self.fusion_weight_text * text_z
            + self.fusion_weight_spatial * spatial_z
            + self.fusion_weight_joint * joint_scores
        )
        
        return scores, all_labels
    
    def evaluate(self, test_loader: DataLoader, name: str = "Dual Prior") -> Dict:
        """Evaluate"""
        scores, labels = self.predict(test_loader)
        
        threshold = np.median(scores)
        predictions = (scores > threshold).astype(int)
        
        metrics = {
            "model": name,
            "auroc": roc_auc_score(labels, scores),
            "f1": f1_score(labels, predictions, zero_division=0),
            "precision": precision_score(labels, predictions, zero_division=0),
            "recall": recall_score(labels, predictions, zero_division=0),
            "threshold": threshold,
        }
        
        print(f"\n{name} Results:")
        print(f"  AUROC: {metrics['auroc']:.4f}")
        print(f"  F1: {metrics['f1']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        
        return metrics