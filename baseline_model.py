"""
Baseline Model for Real Datasets
Works with Avenue, UCSDped, ShanghaiTech, and custom video datasets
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


class ContrastiveProjectionHead(nn.Module):
    """Simple projection head for contrastive learning"""
    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class BaselineAnomalyDetector:
    """Baseline: Contrastive Learning + Isolation Forest for real datasets"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.feature_extractor = None
        self.projection_head = None
        self.isolation_forest = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
        self._init_dinov2()
    
    def _init_dinov2(self):
        """Initialize DinoV2 feature extractor (frozen)"""
        try:
            # Try to load DinoV2
            self.feature_extractor = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        except Exception as e:
            print(f"⚠️  DinoV2 not available ({e}), using ResNet50 fallback")
            import torchvision.models as models
            self.feature_extractor = models.resnet50(pretrained=True)
            self.feature_extractor = nn.Sequential(*list(self.feature_extractor.children())[:-1])
        
        # Freeze feature extractor
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_extractor = self.feature_extractor.to(self.device)
        self.feature_extractor.eval()
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            features = self.feature_extractor(dummy_input)
            if len(features.shape) > 2:
                features = features.reshape(features.size(0), -1)
            feature_dim = features.shape[-1]
        
        print(f"✓ Feature extractor initialized (dim: {feature_dim})")
        
        # Initialize projection head
        self.projection_head = ContrastiveProjectionHead(
            input_dim=feature_dim,
            hidden_dim=256,
            output_dim=128
        ).to(self.device)
    
    def _extract_features(self, images: torch.Tensor) -> np.ndarray:
        """Extract features using DinoV2"""
        with torch.no_grad():
            images = images.to(self.device)
            features = self.feature_extractor(images)
            
            if len(features.shape) > 2:
                features = features.reshape(features.size(0), -1)
            
            projected = self.projection_head(features)
        
        return projected.cpu().numpy()
    
    def contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
        """Simple stable contrastive objective for paired views"""
        sim = F.cosine_similarity(z1, z2, dim=-1)
        loss = (1.0 - sim).mean()
        return loss
    
    def train(self, train_loader: DataLoader, epochs: int = 10, lr: float = 1e-3):
        """Train projection head with contrastive loss"""
        self.projection_head.train()
        
        optimizer = torch.optim.Adam(self.projection_head.parameters(), lr=lr)
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            for batch_idx, (images, _) in enumerate(train_loader):
                # Create augmented pairs (same image twice, in practice would use augmentation)
                z1 = self.projection_head(self._extract_features_batch(images))
                z2 = self.projection_head(self._extract_features_batch(images))
                
                loss = self.contrastive_loss(z1, z2)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
    
    def _extract_features_batch(self, images: torch.Tensor) -> torch.Tensor:
        """Extract features for a batch"""
        with torch.no_grad():
            images = images.to(self.device)
            features = self.feature_extractor(images)
            
            if len(features.shape) > 2:
                features = features.reshape(features.size(0), -1)
        
        return features.to(self.device)
    
    def fit_anomaly_detector(self, normal_loader: DataLoader):
        """Fit Isolation Forest on normal data features"""
        print("\nFitting Isolation Forest on normal data...")
        
        all_features = []
        with torch.no_grad():
            for images, labels in normal_loader:
                # Only use normal samples (label = 0)
                normal_mask = labels == 0
                if normal_mask.sum() > 0:
                    normal_images = images[normal_mask]
                    features = self._extract_features_batch(normal_images)
                    all_features.append(features.cpu().numpy())
        
        all_features = np.concatenate(all_features, axis=0)
        
        print(f"Using {all_features.shape[0]} normal samples for training")
        
        # Standardize
        all_features = self.scaler.fit_transform(all_features)
        
        # Fit Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_jobs=-1
        )
        self.isolation_forest.fit(all_features)
        
        self.is_trained = True
        print(f"✓ Isolation Forest fitted on {all_features.shape[0]} normal samples")
    
    def predict(self, test_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomaly scores for test data"""
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call fit_anomaly_detector first.")
        
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                features = self._extract_features_batch(images)
                all_features.append(features.cpu().numpy())
                all_labels.append(labels.numpy())
        
        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        # Standardize using training scaler
        all_features = self.scaler.transform(all_features)
        
        # Get anomaly scores (negative of isolation score)
        scores = -self.isolation_forest.score_samples(all_features)
        
        return scores, all_labels
    
    def evaluate(self, test_loader: DataLoader, name: str = "Baseline") -> Dict:
        """Evaluate model on test set"""
        scores, labels = self.predict(test_loader)
        
        # Threshold at median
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


def main():
    """Example usage with real datasets"""
    import importlib.util
    module_path = Path(__file__).parent / "0_real_dataset_loader.py"
    spec = importlib.util.spec_from_file_location("real_dataset_loader", module_path)
    dataset_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset_module)
    get_dataset = dataset_module.get_dataset
    
    print("="*70)
    print("BASELINE MODEL WITH REAL DATASETS")
    print("="*70)
    
    # ========== OPTION 1: Custom Video Dataset ==========
    print("\n" + "="*70)
    print("OPTION 1: Custom Video Dataset")
    print("="*70)
    print("""
    Expected structure:
    my_dataset/
    ├── normal/
    │   ├── normal_video1.mp4
    │   ├── normal_video2.avi
    │   └── normal_frames/ (or individual .jpg files)
    └── anomaly/
        ├── anomaly_video1.mp4
        └── anomaly_frames/
    
    To use:
    1. Set dataset_dir to your dataset path
    2. Uncomment the code below
    """)
    
    # Uncomment to use custom dataset:
    # dataset_dir = "/path/to/my_dataset"  # ← CHANGE THIS
    # dataset = get_dataset('custom', dataset_dir, extract_videos=True, skip_frames=4)
    # train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    # test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    # ========== OPTION 2: Avenue Dataset ==========
    print("\n" + "="*70)
    print("OPTION 2: Avenue Dataset")
    print("="*70)
    print("""
    Download from:
    http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
    
    Expected structure after extraction:
    avenue_dataset/
    ├── training_videos/
    │   └── 01.avi, 02.avi, ...
    ├── testing_videos/
    │   └── 01.avi, 02.avi, ...
    └── ground_truth_demo/
        └── (ground truth annotations)
    
    To use:
    1. Download and extract Avenue dataset
    2. Set dataset_dir to avenue root path
    3. Uncomment the code below
    """)
    
    # Uncomment to use Avenue:
    # dataset_dir = "/path/to/avenue_dataset"  # ← CHANGE THIS
    # train_dataset = get_dataset('avenue', dataset_dir, split='train')
    # test_dataset = get_dataset('avenue', dataset_dir, split='test')
    # train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    # test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # ========== OPTION 3: UCSD Pedestrian Dataset ==========
    print("\n" + "="*70)
    print("OPTION 3: UCSD Pedestrian Dataset")
    print("="*70)
    print("""
    Download from:
    http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
    
    Expected structure:
    UCSDped1/
    ├── Train/
    │   └── Train001.tif, Train002.tif, ...
    ├── Test/
    │   └── Test001.tif, Test002.tif, ...
    └── Test/Gt/ (ground truth)
        └── Gt001_001.bmp, ...
    
    To use:
    1. Download UCSD Ped1 or Ped2
    2. Set dataset_dir to UCSDped root
    3. Uncomment the code below
    """)
    
    # Uncomment to use UCSD:
    # dataset_dir = "/path/to/UCSDped1"  # ← CHANGE THIS
    # train_dataset = get_dataset('ucsd', dataset_dir, split='train')
    # test_dataset = get_dataset('ucsd', dataset_dir, split='test')
    # train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    # test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # ========== TEMPLATE: Complete Example ==========
    print("\n" + "="*70)
    print("TEMPLATE: Complete Training Example")
    print("="*70)
    print("""
    # Step 1: Load dataset
    from 0_real_dataset_loader import get_dataset
    from torch.utils.data import DataLoader
    
    dataset = get_dataset('custom', '/path/to/dataset')
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    # Step 2: Initialize detector
    detector = BaselineAnomalyDetector()
    
    # Step 3: Train
    detector.train(train_loader, epochs=10)
    
    # Step 4: Fit anomaly detector
    detector.fit_anomaly_detector(train_loader)
    
    # Step 5: Evaluate
    metrics = detector.evaluate(test_loader)
    
    # Step 6: Save metrics
    import json
    with open('baseline_results.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    """)


if __name__ == "__main__":
    main()