# Architecture and Logic Guide

This document explains the full design and inference logic for the three core variants:

- Baseline
- Text Prior
- Heatmap Prior

The goal is to make clear what each model does, why it exists, and how anomaly scores are computed.

---

## 1) Shared Problem Setup

All three approaches solve frame-level anomaly detection:

- Input: surveillance frames
- Output: anomaly score per frame (higher means more anomalous)

Common ideas:

- A frozen visual backbone (DinoV2, with ResNet fallback)
- Normal-data-driven anomaly modeling (Isolation Forest)
- Evaluation with AUROC, F1, Precision, Recall

---

## 2) Baseline Architecture

File: `2_baseline_model_real_data.py`

### 2.1 Components

1. **Feature extractor**
   - DinoV2 (`dinov2_vits14`) when available
   - ResNet50 fallback otherwise
   - Backbone is frozen (no finetuning)

2. **Projection head**
   - Small MLP: input dim -> 256 -> 128
   - Output normalized embedding

3. **Anomaly model**
   - Isolation Forest trained on normal samples only
   - Features standardized using `StandardScaler`

### 2.2 Training Logic

1. Load train batches
2. Extract frozen visual features
3. Train projection head with simple contrastive objective
4. Filter normal-labeled samples
5. Fit scaler + Isolation Forest on normal features

### 2.3 Prediction Logic

1. Extract test features
2. Apply training scaler
3. Compute anomaly score:
   - `score = -isolation_forest.score_samples(features)`

This baseline defines the core ranking signal used by the prior variants.

---

## 3) Text Prior Architecture

File: `3_text_prior_model_real_data.py`

### 3.1 Motivation

Baseline sees only appearance. Text prior injects semantic guidance:

- What kinds of behavior are anomalous?
- What is normal behavior in this domain?

### 3.2 Components

1. **Vision features**
   - CLIP image encoder if CLIP is available
   - DinoV2/ResNet features otherwise

2. **Text embeddings**
   - A prompt set for anomaly classes (`crowding`, `loitering`, `intrusion`, `rapid_motion`)
   - A prompt set for `normal`
   - Encoded via CLIP text encoder (or fallback vectors)

3. **Text-guided score**
   - For each frame feature:
     - Compute similarity to anomaly text embeddings
     - Compute similarity to normal text embedding
   - Prior score:
     - `text_score = max(anomaly_similarity) - normal_similarity`

4. **Fusion over baseline**
   - Baseline-like vision score is still computed (vision IF)
   - Text prior contributes as an additional calibrated term
   - Fusion weight is selected to maximize training AUROC

### 3.3 Why this helps

- Adds semantic bias where pure visual OOD is ambiguous
- Helps distinguish unusual behavior from just unusual appearance

---

## 4) Heatmap Prior Architecture

File: `4_heatmap_prior_model_real_data.py`

### 4.1 Motivation

Not all regions are equally important in surveillance.
Heatmap prior tells the system where anomalies are likely.

### 4.2 Components

1. **Dataset-aware spatial heatmap**
   - Different ROI templates for:
     - `custom`
     - `avenue`
     - `ucsd`
     - `shanghaitech`
   - Can blend with a learned spatial template from train data

2. **Spatial attention module**
   - Lightweight conv1d attention on feature channels/positions
   - Produces spatial attention weights

3. **ROI-weighted visual features**
   - Combine attention weights and heatmap weights
   - Modulate visual feature strength based on ROI importance

4. **Spatial prior score**
   - Handcrafted spatial anomaly cues:
     - activity in low-priority regions
     - top-region activity
     - occupancy/density proxies
     - color outlier proxies

5. **Fusion over baseline**
   - Baseline-like vision anomaly score
   - Optional joint IF score on ROI-weighted features
   - Spatial prior score (normalized)
   - Validation-based weight selection

### 4.3 Why this helps

- Suppresses irrelevant background
- Emphasizes anomalous activity in critical zones
- Can improve robustness when anomalies are location-dependent

---

## 5) Score Form Summary

The high-level scoring pattern is:

- **Baseline**:  
  `S = S_vision`

- **Text Prior**:  
  `S = S_vision + w_text * Z_text`

- **Heatmap Prior**:  
  `S = S_vision + w_spatial * Z_spatial + w_joint * S_joint`

Where:

- `S_vision` is baseline-like Isolation Forest score
- `Z_text` is normalized text prior score
- `Z_spatial` is normalized spatial prior score
- `S_joint` is optional joint score from ROI-weighted features
- Weights are selected from train/validation behavior

---

## 6) Practical Notes

1. If priors are weak or noisy, best weights can collapse to zero.
2. Very high AUROC can indicate train/test leakage (especially frame-level random split).
3. For real deployments:
   - use video-level grouped split
   - tune prompts per camera/site
   - define ROI masks per scene
   - add temporal motion cues for spatial priors

---

## 7) One-Line Comparison

- **Baseline**: strongest pure visual OOD reference.
- **Text Prior**: baseline + semantic anomaly intent.
- **Heatmap Prior**: baseline + spatial relevance and region anomaly cues.

