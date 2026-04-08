"""
Real Surveillance Dataset Loader
Supports: Avenue, UCSDped, ShanghaiTech, UMN, and custom video datasets
"""

import os
import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')


class VideoFrameExtractor:
    """Extract frames from video files"""
    
    @staticmethod
    def extract_frames(video_path: str, output_dir: str, 
                      skip_frames: int = 1, max_frames: Optional[int] = None) -> List[str]:
        """
        Extract frames from video file
        
        Args:
            video_path: Path to video file
            output_dir: Where to save frames
            skip_frames: Extract every nth frame (reduce storage)
            max_frames: Maximum frames to extract (None = all)
        
        Returns:
            List of saved frame paths
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        saved_frames = []
        frame_idx = 0
        extracted_count = 0
        
        print(f"Extracting frames from {Path(video_path).name}...")
        print(f"Total frames: {frame_count}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames if requested
            if frame_idx % skip_frames == 0:
                if max_frames and extracted_count >= max_frames:
                    break
                
                # Save frame
                frame_path = Path(output_dir) / f"frame_{extracted_count:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                saved_frames.append(str(frame_path))
                extracted_count += 1
                
                if (extracted_count + 1) % 100 == 0:
                    print(f"  Extracted {extracted_count} frames...")
            
            frame_idx += 1
        
        cap.release()
        print(f"✓ Extracted {extracted_count} frames")
        return saved_frames


class AvenueDataset(Dataset):
    """
    Avenue Dataset (CUHK-Avenue)
    Download from: http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
    
    Structure:
    avenue_dataset/
    ├── training_videos/
    │   └── 01.avi, 02.avi, ...
    ├── testing_videos/
    │   └── 01.avi, 02.avi, ...
    └── ground_truth_demo/
        └── 01_s.mat, 02_s.mat, ... (or JSON with anomaly frames)
    """
    
    def __init__(self, dataset_dir: str, split: str = 'train', 
                 preprocess: bool = True, skip_frames: int = 2):
        """
        Args:
            dataset_dir: Path to Avenue dataset root
            split: 'train' or 'test'
            preprocess: Extract frames from videos if not already done
            skip_frames: Extract every nth frame
        """
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        
        # Determine video folder
        if split == 'train':
            video_dir = self.dataset_dir / 'training_videos'
        else:
            video_dir = self.dataset_dir / 'testing_videos'
        
        # Extract frames if needed
        frames_dir = self.dataset_dir / f'frames_{split}'
        if preprocess and not frames_dir.exists():
            print(f"Extracting {split} frames...")
            self._extract_all_videos(video_dir, frames_dir, skip_frames)
        
        # Load frame paths
        self.frame_paths = sorted(list(frames_dir.glob('**/*.jpg')))
        
        # Load ground truth (anomaly labels)
        self.anomaly_frames = self._load_ground_truth()
        
        print(f"✓ Avenue {split}: {len(self.frame_paths)} frames")
    
    def _extract_all_videos(self, video_dir: Path, output_dir: Path, skip_frames: int):
        """Extract all videos in directory"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for video_file in sorted(video_dir.glob('*.avi')):
            video_num = video_file.stem
            video_output = output_dir / video_num
            VideoFrameExtractor.extract_frames(
                str(video_file), 
                str(video_output),
                skip_frames=skip_frames
            )
    
    def _load_ground_truth(self) -> set:
        """Load anomaly frame indices"""
        # For Avenue, we need to load ground truth annotations
        # This is a simplified version - actual format depends on your GT file
        gt_dir = self.dataset_dir / 'ground_truth_demo'
        
        anomaly_frames = set()
        
        # Try to load from JSON (if converted from .mat)
        gt_json = gt_dir / f'{self.split}_gt.json'
        if gt_json.exists():
            with open(gt_json, 'r') as f:
                gt_data = json.load(f)
                anomaly_frames = set(gt_data.get('anomaly_frames', []))
        
        return anomaly_frames
    
    def __len__(self):
        return len(self.frame_paths)
    
    def __getitem__(self, idx):
        frame_path = self.frame_paths[idx]
        frame = cv2.imread(str(frame_path))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(frame).float() / 255.0
        frame = frame.permute(2, 0, 1)  # HWC -> CHW
        
        # Resize to 224x224
        frame = torch.nn.functional.interpolate(
            frame.unsqueeze(0), size=(224, 224), mode='bilinear'
        ).squeeze(0)
        
        # Get label (if available)
        frame_num = int(frame_path.stem.split('_')[-1])
        label = 1 if frame_num in self.anomaly_frames else 0
        
        return frame, label


class UCSDPedDataset(Dataset):
    """
    UCSD Pedestrian Dataset (Ped1, Ped2)
    Download from: http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
    
    Structure:
    UCSDped1/
    ├── Train/
    │   └── Train001.tif, Train002.tif, ...
    ├── Test/
    │   └── Test001.tif, Test002.tif, ...
    └── Test/Gt/ (ground truth)
        └── Gt001_001.bmp, ...
    """
    
    def __init__(self, dataset_dir: str, split: str = 'train'):
        """
        Args:
            dataset_dir: Path to UCSDped dataset root
            split: 'train' or 'test'
        """
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        
        # Get frame paths
        if split == 'train':
            frame_dir = self.dataset_dir / 'Train'
        else:
            frame_dir = self.dataset_dir / 'Test'
        
        self.frame_paths = sorted(list(frame_dir.glob('*.tif')) + list(frame_dir.glob('*.jpg')))
        
        # Load ground truth
        self.anomaly_frames = self._load_ground_truth()
        
        print(f"✓ UCSDped {split}: {len(self.frame_paths)} frames")
    
    def _load_ground_truth(self) -> Dict[int, np.ndarray]:
        """Load ground truth masks"""
        gt_dir = self.dataset_dir / 'Test' / 'Gt'
        anomaly_frames = {}
        
        if gt_dir.exists():
            for gt_file in sorted(gt_dir.glob('*.bmp')):
                frame_num = int(gt_file.stem.split('_')[-1])
                gt_mask = cv2.imread(str(gt_file), cv2.IMREAD_GRAYSCALE)
                anomaly_frames[frame_num] = gt_mask
        
        return anomaly_frames
    
    def __len__(self):
        return len(self.frame_paths)
    
    def __getitem__(self, idx):
        frame_path = self.frame_paths[idx]
        frame = cv2.imread(str(frame_path))
        
        if frame is None:
            # Try reading as tif
            import tifffile
            frame = tifffile.imread(str(frame_path))
            if len(frame.shape) == 2:
                frame = np.stack([frame] * 3, axis=-1)
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.shape[2] == 3 else frame
        frame = torch.from_numpy(frame).float() / 255.0
        
        if len(frame.shape) == 2:
            frame = frame.unsqueeze(0).repeat(3, 1, 1)
        else:
            frame = frame.permute(2, 0, 1)
        
        # Resize to 224x224
        frame = torch.nn.functional.interpolate(
            frame.unsqueeze(0), size=(224, 224), mode='bilinear'
        ).squeeze(0)
        
        # Get label
        frame_num = int(frame_path.stem.lstrip('Test').lstrip('Train'))
        label = 1 if frame_num in self.anomaly_frames else 0
        
        return frame, label


class CustomVideoDataset(Dataset):
    """
    Custom dataset from video files and/or image directories
    
    Structure:
    custom_dataset/
    ├── normal/
    │   ├── video1.mp4, video2.avi
    │   └── OR frame_001.jpg, frame_002.jpg, ...
    ├── anomaly/
    │   ├── video1.mp4
    │   └── OR frame_001.jpg, ...
    """
    
    def __init__(self, dataset_dir: str, normal_dir: str = 'normal',
                 anomaly_dir: str = 'anomaly', extract_videos: bool = True,
                 skip_frames: int = 2):
        """
        Args:
            dataset_dir: Root directory
            normal_dir: Subdirectory for normal videos/frames
            anomaly_dir: Subdirectory for anomaly videos/frames
            extract_videos: If True, extract frames from video files
            skip_frames: Extract every nth frame from videos
        """
        self.dataset_dir = Path(dataset_dir)
        
        # Create frames directories if needed
        normal_frames_dir = self.dataset_dir / 'normal_frames'
        anomaly_frames_dir = self.dataset_dir / 'anomaly_frames'
        
        # Load normal frames
        normal_src = self.dataset_dir / normal_dir
        if extract_videos and normal_src.exists():
            self.normal_frames = self._load_or_extract(
                normal_src, normal_frames_dir, skip_frames
            )
        else:
            self.normal_frames = sorted(list(normal_frames_dir.glob('**/*.jpg')))
        
        # Load anomaly frames
        anomaly_src = self.dataset_dir / anomaly_dir
        if extract_videos and anomaly_src.exists():
            self.anomaly_frames = self._load_or_extract(
                anomaly_src, anomaly_frames_dir, skip_frames
            )
        else:
            self.anomaly_frames = sorted(list(anomaly_frames_dir.glob('**/*.jpg')))
        
        # Combine with labels
        self.frame_paths = []
        self.labels = []
        
        for frame_path in self.normal_frames:
            if Path(frame_path).exists():
                self.frame_paths.append(frame_path)
                self.labels.append(0)  # Normal
        
        for frame_path in self.anomaly_frames:
            if Path(frame_path).exists():
                self.frame_paths.append(frame_path)
                self.labels.append(1)  # Anomaly
        
        print(f"✓ Custom Dataset:")
        print(f"  Normal frames: {sum(1 for l in self.labels if l == 0)}")
        print(f"  Anomaly frames: {sum(1 for l in self.labels if l == 1)}")
    
    def _load_or_extract(self, src_dir: Path, dst_dir: Path, skip_frames: int) -> List[str]:
        """Load frames or extract from videos"""
        dst_dir.mkdir(parents=True, exist_ok=True)
        
        frame_paths = []
        
        # Check for existing frames
        existing_frames = sorted(list(dst_dir.glob('**/*.jpg')))
        if existing_frames:
            return existing_frames
        
        # Extract from videos
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        for video_file in sorted(src_dir.glob('*')):
            if video_file.suffix.lower() in video_extensions:
                frames = VideoFrameExtractor.extract_frames(
                    str(video_file),
                    str(dst_dir / video_file.stem),
                    skip_frames=skip_frames
                )
                frame_paths.extend(frames)
        
        # Or load existing images
        for img_file in sorted(src_dir.glob('**/*.jpg')) + sorted(src_dir.glob('**/*.png')):
            frame_paths.append(str(img_file))
        
        return frame_paths
    
    def __len__(self):
        return len(self.frame_paths)
    
    def __getitem__(self, idx):
        frame_path = self.frame_paths[idx]
        frame = cv2.imread(frame_path)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(frame).float() / 255.0
        frame = frame.permute(2, 0, 1)
        
        # Resize to 224x224
        frame = torch.nn.functional.interpolate(
            frame.unsqueeze(0), size=(224, 224), mode='bilinear'
        ).squeeze(0)
        
        label = self.labels[idx]
        return frame, label


class ShanghaiTechDataset(Dataset):
    """
    ShanghaiTech Dataset
    Download from: https://github.com/mousenotmos/ShanghaiTechDataset
    
    Structure:
    shanghaitech/
    ├── training/
    │   ├── videos/
    │   └── frames/
    ├── testing/
    │   ├── videos/
    │   └── frames/
    """
    
    def __init__(self, dataset_dir: str, split: str = 'training', 
                 preprocess: bool = True, skip_frames: int = 4):
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        
        # Get video/frame directories
        video_dir = self.dataset_dir / split / 'videos'
        frames_dir = self.dataset_dir / split / 'frames'
        
        # Extract frames if needed
        if preprocess and not frames_dir.exists() and video_dir.exists():
            print(f"Extracting {split} frames...")
            self._extract_all_videos(video_dir, frames_dir, skip_frames)
        
        # Load frame paths
        self.frame_paths = sorted(list(frames_dir.glob('**/*.jpg')))
        
        # Load ground truth
        self.anomaly_frames = self._load_ground_truth()
        
        print(f"✓ ShanghaiTech {split}: {len(self.frame_paths)} frames")
    
    def _extract_all_videos(self, video_dir: Path, output_dir: Path, skip_frames: int):
        """Extract all videos in directory"""
        for video_file in sorted(video_dir.glob('*.avi')):
            video_num = video_file.stem
            video_output = output_dir / video_num
            VideoFrameExtractor.extract_frames(
                str(video_file),
                str(video_output),
                skip_frames=skip_frames
            )
    
    def _load_ground_truth(self) -> Dict:
        """Load anomaly annotations"""
        gt_dir = self.dataset_dir / self.split / 'test_frame_mask'
        anomaly_frames = {}
        
        if gt_dir.exists():
            for gt_file in sorted(gt_dir.glob('*.npy')):
                video_num = gt_file.stem
                gt_data = np.load(gt_file)
                anomaly_frames[video_num] = gt_data
        
        return anomaly_frames
    
    def __len__(self):
        return len(self.frame_paths)
    
    def __getitem__(self, idx):
        frame_path = self.frame_paths[idx]
        frame = cv2.imread(str(frame_path))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = torch.from_numpy(frame).float() / 255.0
        frame = frame.permute(2, 0, 1)
        
        # Resize to 224x224
        frame = torch.nn.functional.interpolate(
            frame.unsqueeze(0), size=(224, 224), mode='bilinear'
        ).squeeze(0)
        
        # Get label (simplified - requires proper GT matching)
        label = 0  # Modify based on your GT loading
        
        return frame, label


def get_dataset(dataset_name: str, dataset_dir: str, split: str = 'train', **kwargs):
    """
    Load dataset by name
    
    Usage:
        dataset = get_dataset('avenue', '/path/to/avenue', split='train')
        dataset = get_dataset('ucsd', '/path/to/ucsd', split='train')
        dataset = get_dataset('custom', '/path/to/dataset')
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name == 'avenue':
        return AvenueDataset(dataset_dir, split=split, **kwargs)
    elif dataset_name == 'ucsd' or dataset_name == 'ucsdped':
        return UCSDPedDataset(dataset_dir, split=split, **kwargs)
    elif dataset_name == 'shanghaitech':
        return ShanghaiTechDataset(dataset_dir, split=split, **kwargs)
    elif dataset_name == 'custom':
        return CustomVideoDataset(dataset_dir, **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


if __name__ == "__main__":
    # Example usage
    print("Real Dataset Loaders")
    print("="*60)
    
    # Example 1: Custom dataset
    print("\nExample 1: Custom Video Dataset")
    print("-"*60)
    print("""
    Structure:
    my_dataset/
    ├── normal/
    │   ├── normal_video1.mp4
    │   ├── normal_video2.avi
    │   └── normal_frames/ (or individual .jpg files)
    ├── anomaly/
    │   ├── anomaly_video1.mp4
    │   └── anomaly_frames/
    
    Usage:
    dataset = get_dataset('custom', '/path/to/my_dataset')
    loader = DataLoader(dataset, batch_size=16)
    """)
    
    # Example 2: Avenue
    print("\nExample 2: Avenue Dataset")
    print("-"*60)
    print("""
    Download from:
    http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html
    
    Usage:
    dataset = get_dataset('avenue', '/path/to/avenue', split='train')
    loader = DataLoader(dataset, batch_size=16)
    """)
    
    # Example 3: UCSD Pedestrian
    print("\nExample 3: UCSD Pedestrian Dataset")
    print("-"*60)
    print("""
    Download from:
    http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
    
    Usage:
    dataset = get_dataset('ucsd', '/path/to/ucsdped1', split='train')
    loader = DataLoader(dataset, batch_size=16)
    """)