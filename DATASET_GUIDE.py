"""
REAL DATASET GUIDE
How to use the updated code with actual surveillance video datasets
"""

# ============================================================================
# 1. QUICK START WITH REAL DATA
# ============================================================================

"""
Option A: Using Custom Video/Image Dataset (Easiest)
────────────────────────────────────────────────────

1. Prepare your data:
   
   my_surveillance_data/
   ├── normal/
   │   ├── video_001.mp4
   │   ├── video_002.avi
   │   └── (or frame_0001.jpg, frame_0002.jpg, ...)
   └── anomaly/
       ├── anomaly_video_001.mp4
       └── (or frame_0001.jpg, frame_0002.jpg, ...)

2. Run the benchmark:

   python 6_real_dataset_benchmark.py \
       --dataset custom \
       --dataset-dir /path/to/my_surveillance_data \
       --models baseline text_prior heatmap_prior dual_prior \
       --output-dir ./results

3. Check results:
   - results/results.json (detailed metrics)
   - results/comparison.png (performance charts)

────────────────────────────────────────────────────

Option B: Using Pre-recorded Surveillance Datasets
────────────────────────────────────────────────────

The code supports these datasets out of the box:
- Avenue (CUHK)
- UCSDped (Ped1, Ped2)
- ShanghaiTech
- Any custom video/image dataset

See next section for setup.
"""

# ============================================================================
# 2. SUPPORTED DATASETS
# ============================================================================

"""
DATASET 1: AVENUE (Recommended for beginners)
═════════════════════════════════════════════

Download:
  http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html

Structure (after extraction):
  avenue/
  ├── training_videos/
  │   ├── 01.avi
  │   ├── 02.avi
  │   └── ... (16 videos)
  ├── testing_videos/
  │   ├── 01.avi
  │   ├── 02.avi
  │   └── ... (21 videos)
  └── ground_truth_demo/
      ├── 01_s.mat (or JSON)
      ├── 02_s.mat
      └── ...

Usage:
  python 6_real_dataset_benchmark.py \
      --dataset avenue \
      --dataset-dir /path/to/avenue \
      --models baseline text_prior heatmap_prior dual_prior

────────────────────────────────────────────────────

DATASET 2: UCSD PEDESTRIAN
═══════════════════════════

Download:
  http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm
  (Choose Ped1 or Ped2)

Structure:
  UCSDped1/
  ├── Train/
  │   ├── Train001.tif
  │   ├── Train002.tif
  │   └── ... (200 images)
  ├── Test/
  │   ├── Test001.tif
  │   └── ... (200 images)
  └── Test/Gt/
      ├── Gt001_001.bmp
      ├── Gt002_001.bmp
      └── ... (ground truth masks)

Usage:
  python 6_real_dataset_benchmark.py \
      --dataset ucsd \
      --dataset-dir /path/to/UCSDped1 \
      --models baseline text_prior

────────────────────────────────────────────────────

DATASET 3: SHANGHAITECH
═══════════════════════

Download:
  https://github.com/mousenotmos/ShanghaiTechDataset

Structure:
  shanghaitech/
  ├── training/
  │   ├── videos/
  │   └── frames/
  ├── testing/
  │   ├── videos/
  │   └── frames/
  └── ...

Usage:
  python 6_real_dataset_benchmark.py \
      --dataset shanghaitech \
      --dataset-dir /path/to/shanghaitech
"""

# ============================================================================
# 3. DETAILED USAGE EXAMPLES
# ============================================================================

"""
EXAMPLE 1: Run on Custom Video Dataset
═══════════════════════════════════════

Your data structure:
```
~/security_footage/
├── normal_scenes/
│   ├── hallway_monday.mp4
│   ├── hallway_tuesday.mp4
│   └── entrance_morning.avi
└── anomalies/
    ├── fight_detected.mp4
    ├── person_trespassing.avi
    └── crowd_incident.mp4
```

Command:
```bash
python 6_real_dataset_benchmark.py \
    --dataset custom \
    --dataset-dir ~/security_footage \
    --output-dir ~/results
```

What it does:
1. Extracts frames from all videos (4 frames per second by default)
2. Saves to: ~/security_footage/normal_frames/ and ~/security_footage/anomaly_frames/
3. Trains all 4 models on the frames
4. Generates comparison charts and metrics
5. Saves results in ~/results/

────────────────────────────────────────────────────

EXAMPLE 2: Train Individual Models
═══════════════════════════════════

If you want to train/test just one model:

Step 1: Load dataset
```python
from 0_real_dataset_loader import get_dataset
from torch.utils.data import DataLoader

dataset = get_dataset('custom', '/path/to/data')
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(dataset, batch_size=16, shuffle=False)
```

Step 2A: Train baseline
```python
from 2_baseline_model_real_data import BaselineAnomalyDetector

detector = BaselineAnomalyDetector()
detector.train(train_loader, epochs=10)
detector.fit_anomaly_detector(train_loader)
metrics = detector.evaluate(test_loader)
```

Step 2B: Train with text prior
```python
from 3_text_prior_model_real_data import TextPriorAnomalyDetector

detector = TextPriorAnomalyDetector()
detector.fit_detector(train_loader)
metrics = detector.evaluate(test_loader)
```

Step 2C: Train with spatial prior
```python
from 4_heatmap_prior_model_real_data import HeatmapPriorAnomalyDetector

detector = HeatmapPriorAnomalyDetector()
detector.fit_detector(train_loader)
metrics = detector.evaluate(test_loader)
```

Step 2D: Train with dual prior (best)
```python
from 4_heatmap_prior_model_real_data import DualPriorAnomalyDetector

detector = DualPriorAnomalyDetector()
detector.fit_detector(train_loader)
metrics = detector.evaluate(test_loader)
```

Step 3: Save results
```python
import json

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
```

────────────────────────────────────────────────────

EXAMPLE 3: Customize for Your Domain
═════════════════════════════════════

Scenario: You're monitoring a bank entrance with specific anomalies

Step 1: Customize text descriptions (3_text_prior_model_real_data.py)
```python
self.anomaly_descriptions = {
    "unauthorized_access": [
        "Person without authorization badge",
        "Individual bypassing security gate",
        "Attempted forced entry"
    ],
    "crowd_gathering": [
        "Multiple people gathering at entrance",
        "Suspicious group assembly",
        "Unauthorized congregation"
    ],
    "theft": [
        "Person concealing valuables",
        "Suspicious hand movements",
        "Package theft"
    ],
    "normal": [
        "Authorized personnel entering",
        "Regular customer activity",
        "Expected entrance behavior"
    ]
}
```

Step 2: Customize spatial heatmap (4_heatmap_prior_model_real_data.py)
```python
def generate_spatial_heatmap(self, image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    heatmap = np.ones((h, w), dtype=np.float32)
    
    # Security gate area (high interest)
    heatmap[h//4:3*h//4, w//4:3*w//4] = 1.0
    
    # Sides (lower interest)
    heatmap[:, :w//6] = 0.5
    heatmap[:, -w//6:] = 0.5
    
    # Background (low interest)
    heatmap[:h//6, :] = 0.2
    heatmap[-h//6:, :] = 0.2
    
    return heatmap
```

Step 3: Run with custom data
```python
dataset = get_dataset('custom', '/path/to/bank_footage')
loader = DataLoader(dataset, batch_size=16)

detector = DualPriorAnomalyDetector()
detector.fit_detector(loader)
metrics = detector.evaluate(loader)
```
"""

# ============================================================================
# 4. HANDLING DIFFERENT VIDEO FORMATS
# ============================================================================

"""
The code automatically handles:
✓ MP4, AVI, MOV, MKV (video files)
✓ JPG, PNG (image sequences)
✓ Mixed (some videos, some images)

Frame Extraction Options:

Default: Extract every 4th frame (skip_frames=4)
- Fast: ~1 hour video → ~900 frames

Faster: Extract every 10th frame (skip_frames=10)
- Very fast: ~1 hour video → ~360 frames
- Trade-off: Some motion events might be missed

Slower: Extract every frame (skip_frames=1)
- Slow: ~1 hour video → ~3600 frames
- Advantage: Higher temporal resolution

Usage:
dataset = get_dataset(
    'custom',
    '/path/to/data',
    extract_videos=True,
    skip_frames=10  # ← Change this
)
"""

# ============================================================================
# 5. TROUBLESHOOTING
# ============================================================================

"""
ERROR: "No frames found"
─────────────────────

Cause: Dataset structure incorrect
Solution:
1. Check your directory structure matches the examples above
2. Ensure videos are in supported formats (mp4, avi, mov, mkv)
3. Ensure images are jpg or png
4. Make sure files are readable: chmod +r files/*

────────────────────────────────────────────────────

ERROR: "Out of memory"
─────────────────────

Cause: Too many frames or large batch size
Solution:
1. Reduce batch size: DataLoader(batch_size=8)  # instead of 16
2. Extract fewer frames: skip_frames=10 instead of 4
3. Use smaller video clip (1-5 minutes instead of full video)
4. Reduce frame resolution in video preprocessing

────────────────────────────────────────────────────

ERROR: "DinoV2 download failed"
──────────────────────────────

Cause: Network issue or model unavailable
Solution:
Code automatically falls back to ResNet50
- Slightly slower but should work
- Check internet connection
- Try again later

────────────────────────────────────────────────────

ERROR: "CLIP not found"
──────────────────────

Cause: CLIP library not installed
Solution:
pip install git+https://github.com/openai/CLIP.git

Or use the fallback (simpler embeddings, still works)
"""

# ============================================================================
# 6. NEXT STEPS AFTER BENCHMARKING
# ============================================================================

"""
1. REVIEW RESULTS
   - Open results/comparison.png to see performance
   - Read results/results.json for metrics
   - Note which model performs best

2. CUSTOMIZE TEXT PRIORS
   - Edit 3_text_prior_model_real_data.py
   - Update anomaly_descriptions for your domain
   - Re-run: python 6_real_dataset_benchmark.py --models text_prior

3. ADJUST SPATIAL HEATMAP
   - Edit generate_spatial_heatmap() in 4_heatmap_prior_model_real_data.py
   - Define regions of interest for your specific camera angle
   - Re-run: python 6_real_dataset_benchmark.py --models heatmap_prior

4. DEPLOY
   - Use the best performing model
   - Example: DualPriorAnomalyDetector typically achieves best AUROC
   - Inference script: See 6_real_dataset_benchmark.py for eval loop

5. MONITOR & IMPROVE
   - Collect false positives/negatives
   - Add to training data
   - Re-train detector periodically
"""

# ============================================================================
# 7. FILE ORGANIZATION
# ============================================================================

"""
Real Data Code Files:
────────────────────
0_real_dataset_loader.py              ← Dataset loading (Avenue, UCSD, custom)
2_baseline_model_real_data.py          ← Baseline (Contrastive + IF)
3_text_prior_model_real_data.py        ← Text semantic guidance
4_heatmap_prior_model_real_data.py     ← Spatial + Dual prior
5_dual_prior_combined_model_real_data.py ← Imports from 4_heatmap_prior
6_real_dataset_benchmark.py            ← Run all models + compare

Usage Flow:
──────────
6_real_dataset_benchmark.py (main entry point)
    ↓
0_real_dataset_loader.py (loads your data)
    ↓
2_baseline_model_real_data.py (trains baseline)
3_text_prior_model_real_data.py (trains text prior)
4_heatmap_prior_model_real_data.py (trains spatial & dual)
    ↓
Generates: results.json, comparison.png
"""

if __name__ == "__main__":
    print("""
    ════════════════════════════════════════════════════════════════
    REAL DATASET GUIDE
    ════════════════════════════════════════════════════════════════
    
    See source code for full documentation
    
    Quick start:
    
    1. Prepare your data in this structure:
       my_data/
       ├── normal/
       │   ├── video1.mp4
       │   ├── video2.avi
       │   └── frame_001.jpg
       └── anomaly/
           ├── video1.mp4
           └── frame_001.jpg
    
    2. Run benchmark:
       python 6_real_dataset_benchmark.py \\
           --dataset custom \\
           --dataset-dir /path/to/my_data
    
    3. Check results in results/ directory
    
    For more info, see: 0_real_dataset_loader.py docstrings
    """)