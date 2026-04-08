"""
Text Prior Model for Real Datasets
CLIP-Based Semantic Guidance for Anomaly Detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import json
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class TextPriorAnomalyDetector:
    """Anomaly detection with domain-specific text priors for real datasets"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.feature_extractor = None
        self.text_encoder = None
        self.isolation_forest = None
        self.vision_isolation_forest = None
        self.scaler = StandardScaler()
        self.vision_scaler = StandardScaler()
        self.text_embeddings = {}
        self.text_score_mean = 0.0
        self.text_score_std = 1.0
        self.fusion_weight_text = 0.0
        self.is_trained = False
        
        self._init_models()
        self._init_text_priors()
    
    def _init_models(self):
        """Initialize vision and text encoders"""
        try:
            import clip
            self.clip_model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            self.using_clip = True
            self.feature_dim = 512
            print("✓ CLIP loaded successfully")
        except:
            print("⚠️  CLIP not available, using fallback text embeddings")
            self.using_clip = False
            try:
                self.feature_extractor = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
            except:
                import torchvision.models as models
                self.feature_extractor = models.resnet50(pretrained=True)
                self.feature_extractor = nn.Sequential(*list(self.feature_extractor.children())[:-1])
            
            for param in self.feature_extractor.parameters():
                param.requires_grad = False
            
            self.feature_extractor = self.feature_extractor.to(self.device)
            self.feature_extractor.eval()
            with torch.no_grad():
                dummy = torch.randn(1, 3, 224, 224).to(self.device)
                feat = self.feature_extractor(dummy)
                if len(feat.shape) > 2:
                    feat = feat.reshape(feat.size(0), -1)
                self.feature_dim = feat.shape[-1]
    
    def _init_text_priors(self):
        """Initialize text descriptions for anomalies"""
        self.anomaly_descriptions = {
            "crowding": [
                "A crowd of people gathered together",
                "Multiple people standing very close",
                "High density of pedestrians",
                "People clustered in one area"
            ],
            "loitering": [
                "A person standing in one place for a long time",
                "Someone not moving, waiting",
                "Stationary individual in the scene",
                "Person lingering in the same spot"
            ],
            "intrusion": [
                "Person entering a restricted zone",
                "Unauthorized individual in protected area",
                "Trespasser crossing security boundary",
                "Violation of spatial access control"
            ],
            "rapid_motion": [
                "Person moving very quickly",
                "Running individual in monitored area",
                "Abnormally fast motion",
                "High-speed movement anomaly"
            ],
            "normal": [
                "Normal pedestrian activity",
                "Regular foot traffic",
                "Expected movement pattern",
                "Ordinary surveillance footage"
            ]
        }
        
        if self.using_clip:
            self._encode_texts_clip()
        else:
            self._encode_texts_fallback()
    
    def _encode_texts_clip(self):
        """Encode text descriptions using CLIP"""
        import clip
        
        for anomaly_type, descriptions in self.anomaly_descriptions.items():
            text_embeddings = []
            
            with torch.no_grad():
                for desc in descriptions:
                    tokens = clip.tokenize(desc).to(self.device)
                    embedding = self.clip_model.encode_text(tokens)
                    embedding = F.normalize(embedding, dim=-1)
                    text_embeddings.append(embedding.cpu())
            
            # Average embeddings for each anomaly type
            text_embeddings = torch.cat(text_embeddings, dim=0)
            avg_embedding = text_embeddings.mean(dim=0)
            self.text_embeddings[anomaly_type] = avg_embedding.numpy()
        
        print(f"✓ Text priors initialized for {len(self.anomaly_descriptions)} types")
    
    def _encode_texts_fallback(self):
        """Fallback text encoding"""
        for anomaly_type, descriptions in self.anomaly_descriptions.items():
            if anomaly_type == "crowding":
                embedding = np.array([1.0, 0.8, 0.2, 0.1, 0.0] + [0] * (self.feature_dim - 5))
            elif anomaly_type == "loitering":
                embedding = np.array([0.7, 0.9, 0.1, 0.0, 0.0] + [0] * (self.feature_dim - 5))
            elif anomaly_type == "intrusion":
                embedding = np.array([0.6, 0.5, 0.8, 0.0, 0.3] + [0] * (self.feature_dim - 5))
            elif anomaly_type == "rapid_motion":
                embedding = np.array([0.4, 0.2, 0.3, 0.9, 0.1] + [0] * (self.feature_dim - 5))
            else:
                embedding = np.array([0.1, 0.1, 0.1, 0.1, 0.0] + [0] * (self.feature_dim - 5))
            
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            self.text_embeddings[anomaly_type] = embedding
    
    def extract_image_features(self, images: torch.Tensor) -> np.ndarray:
        """Extract image features"""
        if self.using_clip:
            import clip
            with torch.no_grad():
                images = images.to(self.device)
                image_features = self.clip_model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
            return image_features.cpu().numpy()
        else:
            with torch.no_grad():
                images = images.to(self.device)
                features = self.feature_extractor(images)
                if len(features.shape) > 2:
                    features = features.reshape(features.size(0), -1)
                features = F.normalize(features, dim=-1)
            return features.cpu().numpy()
    
    def compute_text_guided_anomaly_scores(self, image_features: np.ndarray) -> np.ndarray:
        """Compute anomaly scores using text priors"""
        anomaly_scores = np.zeros(image_features.shape[0])
        
        normal_embedding = self.text_embeddings['normal']
        anomaly_embeddings = {
            k: v for k, v in self.text_embeddings.items() if k != 'normal'
        }
        
        for i, img_feat in enumerate(image_features):
            anom_sims = [np.dot(img_feat, emb) for emb in anomaly_embeddings.values()]
            max_anom_sim = max(anom_sims)
            normal_sim = np.dot(img_feat, normal_embedding)
            anomaly_scores[i] = max_anom_sim - normal_sim
        
        return anomaly_scores
    
    def fit_detector(self, train_loader: DataLoader):
        """Fit on normal data"""
        print("\nFitting text-guided anomaly detector...")
        
        all_features = []
        all_train_features = []
        all_train_labels = []
        with torch.no_grad():
            for images, labels in train_loader:
                all_train_features.append(self.extract_image_features(images))
                all_train_labels.append(labels.numpy())
                # Only use normal samples
                normal_mask = labels == 0
                if normal_mask.sum() > 0:
                    normal_images = images[normal_mask]
                    features = self.extract_image_features(normal_images)
                    all_features.append(features)
        
        all_features = np.concatenate(all_features, axis=0)
        train_features = np.concatenate(all_train_features, axis=0)
        train_labels = np.concatenate(all_train_labels, axis=0)
        
        print(f"Using {all_features.shape[0]} normal samples for training")
        
        # Compute text-guided scores
        text_scores = self.compute_text_guided_anomaly_scores(all_features)
        self.text_score_mean = float(np.mean(text_scores))
        self.text_score_std = float(np.std(text_scores) + 1e-8)
        
        # Train a dedicated vision-only IF baseline
        vision_train = self.vision_scaler.fit_transform(all_features)
        self.vision_isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_jobs=-1
        )
        self.vision_isolation_forest.fit(vision_train)

        # Train a joint IF to preserve text-feature interaction
        combined_features = np.column_stack([all_features, text_scores[:, np.newaxis]])
        combined_features = self.scaler.fit_transform(combined_features)
        
        # Fit Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_jobs=-1
        )
        self.isolation_forest.fit(combined_features)

        # Baseline-on-top fusion: choose text weight that improves train AUROC.
        train_text = self.compute_text_guided_anomaly_scores(train_features)
        train_text_z = (train_text - self.text_score_mean) / self.text_score_std
        train_vis = self.vision_scaler.transform(train_features)
        train_base = -self.vision_isolation_forest.score_samples(train_vis)
        best_w = 0.0
        best_auroc = roc_auc_score(train_labels, train_base)
        for w in np.linspace(0.0, 1.5, 31):
            candidate = train_base + w * train_text_z
            auroc = roc_auc_score(train_labels, candidate)
            if auroc > best_auroc:
                best_auroc = auroc
                best_w = float(w)
        self.fusion_weight_text = best_w
        print(f"✓ Selected text fusion weight: {self.fusion_weight_text:.3f} (train AUROC: {best_auroc:.4f})")
        
        self.is_trained = True
        print(f"✓ Text-guided detector fitted")
    
    def predict(self, test_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Predict on test data"""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call fit_detector first.")
        
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                features = self.extract_image_features(images)
                all_features.append(features)
                all_labels.append(labels.numpy())
        
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # Compute text-guided scores
        text_scores = self.compute_text_guided_anomaly_scores(all_features)
        
        # Combine
        combined_features = np.column_stack([all_features, text_scores[:, np.newaxis]])
        combined_features = self.scaler.transform(combined_features)
        joint_scores = -self.isolation_forest.score_samples(combined_features)

        # Prior-aware fusion: preserve vision ranking while boosting semantic deviations.
        vision_features = self.vision_scaler.transform(all_features)
        vision_scores = -self.vision_isolation_forest.score_samples(vision_features)
        text_z = (text_scores - self.text_score_mean) / self.text_score_std
        scores = vision_scores + self.fusion_weight_text * text_z
        
        return scores, all_labels
    
    def evaluate(self, test_loader: DataLoader, name: str = "Text Prior") -> Dict:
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