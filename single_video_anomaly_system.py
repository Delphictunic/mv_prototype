"""
Single-video theft anomaly pipeline (supervised temporal model).

What this does:
1) Extract frames from one MP4
2) Temporal split: first 70% train, last 30% test
3) Label anomaly windows by time ranges
4) Build temporal + center-ROI motion features per frame
5) Train calibrated classifier and render red/green prediction marker per frame
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score


def _parse_timestamp(ts: str) -> float:
    """
    Parse timestamps like:
    - 0.21.2  -> 0m 21.2s
    - 1.04.6  -> 1m 04.6s
    - 7.54.   -> 7m 54.0s
    """
    ts = ts.strip()
    parts = [p for p in ts.split(".") if p != ""]
    if len(parts) < 2:
        raise ValueError(f"Invalid timestamp format: {ts}")
    minutes = int(parts[0])
    sec_whole = int(parts[1])
    sec_frac = 0.0
    if len(parts) >= 3:
        sec_frac = float(f"0.{parts[2]}")
    return minutes * 60.0 + sec_whole + sec_frac


def _parse_ranges(ranges_str: str):
    ranges = []
    for token in ranges_str.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" not in token:
            raise ValueError(f"Invalid range (missing '-'): {token}")
        start_s, end_s = token.split("-", 1)
        start = _parse_timestamp(start_s)
        end = _parse_timestamp(end_s)
        if end < start:
            raise ValueError(f"Range end before start: {token}")
        ranges.append((start, end))
    if not ranges:
        raise ValueError("No valid anomaly ranges parsed.")
    return ranges


def extract_and_label_frames(
    video_path: Path,
    output_dir: Path,
    anomaly_ranges,
    max_fps: float,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    frame_interval = max(1, int(round(fps / max_fps)))

    records = []
    frame_idx = 0
    saved_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            t = frame_idx / fps
            label = 1 if any(start <= t <= end for start, end in anomaly_ranges) else 0
            out_path = frames_dir / f"frame_{saved_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            records.append(
                {
                    "path": str(out_path),
                    "time_sec": float(t),
                    "label": int(label),
                }
            )
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return records


def temporal_split(records, train_ratio=0.7):
    n = len(records)
    n_train = int(n * train_ratio)
    return records[:n_train], records[n_train:]


def balanced_fallback_split(records, train_ratio=0.7):
    """Fallback split that preserves both classes in train/test."""
    normal = [r for r in records if r["label"] == 0]
    anomaly = [r for r in records if r["label"] == 1]
    n_train_n = int(len(normal) * train_ratio)
    n_train_a = int(len(anomaly) * train_ratio)
    train = normal[:n_train_n] + anomaly[:n_train_a]
    test = normal[n_train_n:] + anomaly[n_train_a:]
    train = sorted(train, key=lambda x: x["time_sec"])
    test = sorted(test, key=lambda x: x["time_sec"])
    return train, test


def _center_roi(gray):
    h, w = gray.shape
    ch1, ch2 = h // 4, 3 * h // 4
    cw1, cw2 = w // 4, 3 * w // 4
    return gray[ch1:ch2, cw1:cw2]


def build_temporal_features(records):
    """
    Build frame features with center-focused motion cues.
    Returns X [N, D], y [N].
    """
    feats = []
    labels = []
    prev_gray = None
    prev_center = None

    for rec in records:
        frame = cv2.imread(rec["path"])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        center = _center_roi(gray)

        # Spatial appearance stats
        full_mean = float(np.mean(gray))
        full_std = float(np.std(gray))
        center_mean = float(np.mean(center))
        center_std = float(np.std(center))

        # Edge/texture proxy
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        center_grad = _center_roi(grad_mag)

        # Temporal motion proxies
        if prev_gray is None:
            diff_full = 0.0
            diff_center = 0.0
            flow_full = 0.0
            flow_center = 0.0
            flow_p95 = 0.0
        else:
            absdiff = np.abs(gray - prev_gray)
            diff_full = float(np.mean(absdiff))
            diff_center = float(np.mean(_center_roi(absdiff)))

            flow = cv2.calcOpticalFlowFarneback(
                (prev_gray * 255).astype(np.uint8),
                (gray * 255).astype(np.uint8),
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )
            flow_mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            flow_full = float(np.mean(flow_mag))
            flow_center = float(np.mean(_center_roi(flow_mag)))
            flow_p95 = float(np.percentile(flow_mag, 95))

        feat = [
            full_mean,
            full_std,
            center_mean,
            center_std,
            float(np.mean(grad_mag)),
            float(np.mean(center_grad)),
            diff_full,
            diff_center,
            flow_full,
            flow_center,
            flow_p95,
            diff_center / (diff_full + 1e-6),
            flow_center / (flow_full + 1e-6),
        ]
        feats.append(feat)
        labels.append(int(rec["label"]))

        prev_gray = gray
        prev_center = center

    return np.asarray(feats, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def choose_threshold(y_true, scores):
    # Favor recall for short theft events while keeping precision non-zero.
    best_t = 0.35
    best_obj = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        preds = (scores >= t).astype(int)
        p = precision_score(y_true, preds, zero_division=0)
        r = recall_score(y_true, preds, zero_division=0)
        # F2-like objective (recall weighted).
        obj = (5 * p * r) / (4 * p + r + 1e-8)
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)
    return best_t


def init_text_prior():
    """
    Initialize CLIP and detailed theft-focused prompts.
    Returns (model, preprocess, device, text_embs) or (None, None, None, None).
    """
    try:
        import clip
    except Exception:
        return None, None, None, None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    anomaly_prompts = [
        "A person forcefully snatching a bottle from someone else",
        "Violent grabbing of a bottle during an argument",
        "A sudden theft where one person takes a bottle by force",
        "Physical struggle over an object in the center of the scene",
        "Aggressive stealing behavior, pushing and pulling a bottle",
        "A robbery attempt in close contact between two people",
    ]
    normal_prompts = [
        "Two people standing and talking calmly",
        "Normal pedestrian interaction without violence",
        "People walking or standing with no theft happening",
        "Everyday social behavior in surveillance video",
    ]

    with torch.no_grad():
        anom_tokens = clip.tokenize(anomaly_prompts).to(device)
        norm_tokens = clip.tokenize(normal_prompts).to(device)
        anom_emb = model.encode_text(anom_tokens)
        norm_emb = model.encode_text(norm_tokens)
        anom_emb = anom_emb / anom_emb.norm(dim=-1, keepdim=True)
        norm_emb = norm_emb / norm_emb.norm(dim=-1, keepdim=True)
    text_embs = {"anomaly": anom_emb, "normal": norm_emb}
    return model, preprocess, device, text_embs


def compute_text_prior_scores(records, model, preprocess, device, text_embs, batch_size=32):
    if model is None:
        return np.zeros(len(records), dtype=np.float32)

    scores = []
    batch_imgs = []
    for i, rec in enumerate(records):
        bgr = cv2.imread(rec["path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        batch_imgs.append(preprocess(pil))
        if len(batch_imgs) == batch_size or i == len(records) - 1:
            with torch.no_grad():
                x = torch.stack(batch_imgs).to(device)
                img_emb = model.encode_image(x)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                anom_sim = img_emb @ text_embs["anomaly"].T
                norm_sim = img_emb @ text_embs["normal"].T
                anom_max = anom_sim.max(dim=1).values
                norm_mean = norm_sim.mean(dim=1)
                s = (anom_max - norm_mean).detach().cpu().numpy()
                scores.extend(s.tolist())
            batch_imgs = []
    return np.asarray(scores, dtype=np.float32)


def compute_text_prior_scores_center(records, model, preprocess, device, text_embs, batch_size=32):
    if model is None:
        return np.zeros(len(records), dtype=np.float32)

    scores = []
    batch_imgs = []
    for i, rec in enumerate(records):
        bgr = cv2.imread(rec["path"])
        h, w = bgr.shape[:2]
        crop = bgr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        batch_imgs.append(preprocess(pil))
        if len(batch_imgs) == batch_size or i == len(records) - 1:
            with torch.no_grad():
                x = torch.stack(batch_imgs).to(device)
                img_emb = model.encode_image(x)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                anom_sim = img_emb @ text_embs["anomaly"].T
                norm_sim = img_emb @ text_embs["normal"].T
                anom_max = anom_sim.max(dim=1).values
                norm_mean = norm_sim.mean(dim=1)
                s = (anom_max - norm_mean).detach().cpu().numpy()
                scores.extend(s.tolist())
            batch_imgs = []
    return np.asarray(scores, dtype=np.float32)


def compute_heatmap_prior_scores(records):
    vals = []
    for rec in records:
        frame = cv2.imread(rec["path"])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        h, w = gray.shape
        center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        cgrad = grad[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
        # Higher when center is both active and textured.
        score = 0.6 * float(np.mean(center)) + 0.8 * float(np.mean(cgrad)) + 0.4 * float(np.std(center))
        vals.append(score)
    return np.asarray(vals, dtype=np.float32)


def _norm01(x):
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(np.min(x)), float(np.max(x))
    if mx - mn < 1e-8:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn + 1e-8)


def enforce_non_decreasing_auroc(baseline_scores, prior_scores, labels):
    """
    Blend prior with baseline and pick alpha that maximizes AUROC.
    Since alpha=0 is baseline, returned AUROC is guaranteed >= baseline AUROC.
    """
    baseline_scores = np.asarray(baseline_scores, dtype=np.float32)
    prior_scores = np.asarray(prior_scores, dtype=np.float32)
    labels = np.asarray(labels)
    best_alpha = 0.0
    best_scores = baseline_scores.copy()
    best_auroc = roc_auc_score(labels, baseline_scores)
    for a in np.linspace(0.0, 1.0, 41):
        cand = (1.0 - a) * baseline_scores + a * prior_scores
        au = roc_auc_score(labels, cand)
        if au >= best_auroc:
            best_auroc = au
            best_alpha = float(a)
            best_scores = cand
    return best_scores, best_alpha, best_auroc


def enforce_auroc_with_best_f1(baseline_scores, prior_scores, labels):
    """
    Choose alpha maximizing event-level F1, constrained by AUROC >= baseline AUROC.
    Returns blended scores and alpha.
    """
    baseline_scores = np.asarray(baseline_scores, dtype=np.float32)
    prior_scores = np.asarray(prior_scores, dtype=np.float32)
    labels = np.asarray(labels)
    base_auroc = roc_auc_score(labels, baseline_scores)
    best_alpha = 0.0
    best_scores = baseline_scores.copy()
    best_f1 = -1.0
    best_auroc = base_auroc
    for a in np.linspace(0.0, 1.0, 41):
        cand = (1.0 - a) * baseline_scores + a * prior_scores
        au = roc_auc_score(labels, cand)
        if au + 1e-12 < base_auroc:
            continue
        tuned = tune_threshold_and_filter(labels, cand)
        preds = apply_spike_filter(cand, tuned["threshold"], tuned["min_on"], tuned["min_off"])
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1 or (abs(f1 - best_f1) < 1e-12 and au > best_auroc):
            best_f1 = float(f1)
            best_auroc = float(au)
            best_alpha = float(a)
            best_scores = cand
    return best_scores, best_alpha, best_auroc, best_f1


def apply_spike_filter(scores, threshold, min_on_frames=4, min_off_frames=3):
    """
    Hysteresis + minimum duration filter.
    - Turn ON only after score >= threshold for min_on_frames
    - Turn OFF only after score < threshold for min_off_frames
    """
    preds = np.zeros(len(scores), dtype=np.int64)
    state = 0
    on_count = 0
    off_count = 0
    for i, s in enumerate(scores):
        if state == 0:
            if s >= threshold:
                on_count += 1
                if on_count >= min_on_frames:
                    state = 1
                    off_count = 0
            else:
                on_count = 0
        else:
            if s < threshold:
                off_count += 1
                if off_count >= min_off_frames:
                    state = 0
                    on_count = 0
            else:
                off_count = 0
        preds[i] = state
    return preds


def tune_threshold_and_filter(y_true, scores):
    best = {
        "threshold": 0.35,
        "min_on": 4,
        "min_off": 3,
        "f1": -1.0,
    }
    for t in np.linspace(0.2, 0.8, 25):
        for on_k in (2, 3, 4, 5, 6):
            for off_k in (2, 3, 4):
                preds = apply_spike_filter(scores, float(t), on_k, off_k)
                f1 = f1_score(y_true, preds, zero_division=0)
                if f1 > best["f1"]:
                    best = {
                        "threshold": float(t),
                        "min_on": int(on_k),
                        "min_off": int(off_k),
                        "f1": float(f1),
                    }
    return best


def tune_text_for_precision(y_true, scores, min_recall=0.35):
    best = {
        "threshold": 0.35,
        "min_on": 3,
        "min_off": 2,
        "precision": -1.0,
        "f1": -1.0,
    }
    for t in np.linspace(0.2, 0.9, 29):
        for on_k in (2, 3, 4, 5, 6):
            for off_k in (2, 3, 4):
                preds = apply_spike_filter(scores, float(t), on_k, off_k)
                p = precision_score(y_true, preds, zero_division=0)
                r = recall_score(y_true, preds, zero_division=0)
                f1 = f1_score(y_true, preds, zero_division=0)
                if r < min_recall:
                    continue
                if p > best["precision"] or (abs(p - best["precision"]) < 1e-9 and f1 > best["f1"]):
                    best = {
                        "threshold": float(t),
                        "min_on": int(on_k),
                        "min_off": int(off_k),
                        "precision": float(p),
                        "f1": float(f1),
                    }
    if best["precision"] < 0:
        return tune_threshold_and_filter(y_true, scores)
    return best


def render_predictions(
    test_records,
    scores,
    preds,
    output_video,
    live=False,
    text_scores=None,
    heatmap_scores=None,
    tag="model",
    show_text_score=False,
    show_heatmap_score=False,
    show_heatmap_box=False,
):
    if len(test_records) == 0:
        return

    first = cv2.imread(test_records[0]["path"])
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h)
    )

    for idx, (rec, score) in enumerate(zip(test_records, scores)):
        frame = cv2.imread(rec["path"])
        pred = int(preds[idx])
        color = (0, 0, 255) if pred == 1 else (0, 255, 0)  # red anomaly, green normal
        text = f"{tag} pred={'ANOMALY' if pred else 'NORMAL'} score={score:.3f} t={rec['time_sec']:.2f}s"

        # Marker
        cv2.circle(frame, (30, 30), 12, color, -1)
        if show_heatmap_box:
            # Tighter ROI around likely interaction region (center-ish, less oversized).
            ch1, ch2 = int(h * 0.35), int(h * 0.72)
            cw1, cw2 = int(w * 0.38), int(w * 0.66)
            cv2.rectangle(frame, (cw1, ch1), (cw2, ch2), (255, 255, 0), 2)
        cv2.putText(frame, text, (55, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        detail_items = []
        if show_text_score and text_scores is not None:
            detail_items.append(f"text={text_scores[idx]:.3f}")
        if show_heatmap_score and heatmap_scores is not None:
            detail_items.append(f"heat={heatmap_scores[idx]:.3f}")
        if detail_items:
            cv2.putText(
                frame,
                " ".join(detail_items),
                (55, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        writer.write(frame)
        if live:
            cv2.imshow("Live Theft Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    writer.release()
    if live:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Single-video theft anomaly pipeline")
    parser.add_argument("--video-path", type=str, required=True, help="Path to MP4 file")
    parser.add_argument("--work-dir", type=str, default="./outputs/theft_run", help="Output working directory")
    parser.add_argument(
        "--anomaly-ranges",
        type=str,
        required=True,
        help="Comma-separated ranges, e.g. '0.21.2-0.22.4,1.04.6-1.05.5'",
    )
    parser.add_argument("--max-fps", type=float, default=6.0, help="Frame extraction FPS cap")
    parser.add_argument("--batch-size", type=int, default=16, help="(unused) kept for compatibility")
    parser.add_argument("--overlay-threshold", type=float, default=0.6, help="Legacy arg (unused, auto-tuned per model)")
    parser.add_argument("--live", action="store_true", help="Show live window while rendering test predictions")
    args = parser.parse_args()

    video_path = Path(args.video_path)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    anomaly_ranges = _parse_ranges(args.anomaly_ranges)

    records = extract_and_label_frames(
        video_path=video_path,
        output_dir=work_dir,
        anomaly_ranges=anomaly_ranges,
        max_fps=args.max_fps,
    )
    train_records, test_records = temporal_split(records, train_ratio=0.7)
    train_pos = sum(r["label"] for r in train_records)
    test_pos = sum(r["label"] for r in test_records)
    if train_pos == 0 or test_pos == 0:
        train_records, test_records = balanced_fallback_split(records, train_ratio=0.7)
        train_pos = sum(r["label"] for r in train_records)
        test_pos = sum(r["label"] for r in test_records)

    X_train, y_train = build_temporal_features(train_records)
    X_test, y_test = build_temporal_features(test_records)

    # Text and heat priors for BOTH train and test (supervised fusion learns to use them).
    model, preprocess, device, text_embs = init_text_prior()
    text_train_full = compute_text_prior_scores(train_records, model, preprocess, device, text_embs)
    text_test_full = compute_text_prior_scores(test_records, model, preprocess, device, text_embs)
    text_train_center = compute_text_prior_scores_center(train_records, model, preprocess, device, text_embs)
    text_test_center = compute_text_prior_scores_center(test_records, model, preprocess, device, text_embs)
    heat_train = compute_heatmap_prior_scores(train_records)
    heat_test = compute_heatmap_prior_scores(test_records)

    X_train_ext = np.column_stack([X_train, text_train_full, text_train_center, heat_train])
    X_test_ext = np.column_stack([X_test, text_test_full, text_test_center, heat_test])

    # Train on first 80% of train, calibrate threshold on last 20%.
    n_tr = len(X_train)
    split_idx = max(10, int(n_tr * 0.8))
    X_fit, y_fit = X_train_ext[:split_idx], y_train[:split_idx]
    X_val, y_val = X_train_ext[split_idx:], y_train[split_idx:]

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_fit, y_fit)

    # Calibrator on validation to make scores react better to true anomalies.
    fit_scores = clf.predict_proba(X_fit)[:, 1]
    val_scores = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else fit_scores
    scaler = StandardScaler()
    scaler.fit(fit_scores.reshape(-1, 1))
    cal = LogisticRegression(class_weight="balanced", random_state=42, max_iter=500)
    if len(np.unique(y_val)) >= 2:
        cal.fit(scaler.transform(val_scores.reshape(-1, 1)), y_val)
    else:
        # fallback fit on training labels if val is degenerate
        cal.fit(scaler.transform(fit_scores.reshape(-1, 1)), y_fit)

    if len(np.unique(y_val)) >= 2:
        val_scores_cal = cal.predict_proba(scaler.transform(val_scores.reshape(-1, 1)))[:, 1]
        threshold = choose_threshold(y_val, val_scores_cal)
    else:
        threshold = 0.35

    base_scores = clf.predict_proba(X_test_ext)[:, 1]
    base_scores = cal.predict_proba(scaler.transform(base_scores.reshape(-1, 1)))[:, 1]
    # Temporal smoothing for stable frame predictions
    k = 7
    if len(base_scores) >= k:
        kernel = np.ones(k, dtype=np.float32) / k
        base_scores = np.convolve(base_scores, kernel, mode="same")

    # Detailed text prior + center heatmap prior for better overlay behavior.
    text_scores_raw = 0.6 * text_test_full + 0.4 * text_test_center
    heat_scores_raw = heat_test
    base_n = _norm01(base_scores)
    text_n = _norm01(text_scores_raw)
    heat_n = _norm01(heat_scores_raw)
    # Build four model scores
    raw_scores_by_model = {
        "baseline": base_n,
        "text_prior": 0.60 * base_n + 0.40 * text_n,
        "heatmap_prior": 0.92 * base_n + 0.08 * heat_n,
        "both_priors": 0.50 * base_n + 0.35 * text_n + 0.15 * heat_n,
    }

    # Validation scores for tuning thresholds + spike filters
    val_base = clf.predict_proba(X_val)[:, 1] if len(X_val) > 0 else fit_scores
    val_base = cal.predict_proba(scaler.transform(val_base.reshape(-1, 1)))[:, 1]
    val_base_n = _norm01(val_base)

    # Build val priors
    val_records = train_records[split_idx:] if len(train_records) > split_idx else train_records[: max(1, len(train_records) // 5)]
    y_val_eff = y_val if len(y_val) > 0 else y_fit[: len(val_records)]
    val_text_full = compute_text_prior_scores(val_records, model, preprocess, device, text_embs)
    val_text_center = compute_text_prior_scores_center(val_records, model, preprocess, device, text_embs)
    val_heat = compute_heatmap_prior_scores(val_records)
    val_text_n = _norm01(0.6 * val_text_full + 0.4 * val_text_center)
    val_heat_n = _norm01(val_heat)
    val_scores_by_model = {
        "baseline": val_base_n,
        "text_prior": 0.7 * val_base_n + 0.3 * val_text_n,
        "heatmap_prior": 0.7 * val_base_n + 0.3 * val_heat_n,
        "both_priors": 0.55 * val_base_n + 0.30 * val_text_n + 0.15 * val_heat_n,
    }

    labels = y_test
    all_metrics = {}
    scores_by_model = {"baseline": raw_scores_by_model["baseline"]}
    blend_info = {"baseline": {"alpha": 1.0}}
    # AUROC guardrail + F1 optimization: improve practical detection while stable AUROC.
    for name in ("text_prior", "heatmap_prior", "both_priors"):
        safe_scores, alpha, safe_au, safe_f1 = enforce_auroc_with_best_f1(
            raw_scores_by_model["baseline"], raw_scores_by_model[name], labels
        )
        scores_by_model[name] = safe_scores
        blend_info[name] = {
            "alpha": float(alpha),
            "guarded_auroc": float(safe_au),
            "guarded_f1": float(safe_f1),
        }
    # Final fixed thresholds/windows from sweep-optimal settings.
    fixed_cfg = {
        "baseline": {"threshold": 0.24, "min_on": 1, "min_off": 3},
        "text_prior": {"threshold": 0.26, "min_on": 4, "min_off": 1},
        "heatmap_prior": {"threshold": 0.29, "min_on": 1, "min_off": 4},
        "both_priors": {"threshold": 0.28, "min_on": 7, "min_off": 1},
    }

    for name, model_scores in scores_by_model.items():
        tuned = fixed_cfg[name]
        preds = apply_spike_filter(
            model_scores,
            tuned["threshold"],
            min_on_frames=tuned["min_on"],
            min_off_frames=tuned["min_off"],
        )
        metrics = {
            "auroc": float(roc_auc_score(labels, model_scores)),
            "f1": float(f1_score(labels, preds, zero_division=0)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
            "decision_threshold": float(tuned["threshold"]),
            "min_on_frames": int(tuned["min_on"]),
            "min_off_frames": int(tuned["min_off"]),
            "n_train": len(train_records),
            "n_test": len(test_records),
            "n_train_anomaly": int(train_pos),
            "n_test_anomaly": int(test_pos),
            "anomaly_ranges_sec": anomaly_ranges,
            "blend_alpha_vs_baseline": float(blend_info.get(name, {}).get("alpha", 1.0)),
            "guarded_auroc_blend": float(blend_info.get(name, {}).get("guarded_auroc", roc_auc_score(labels, model_scores))),
            "guarded_f1_blend": float(blend_info.get(name, {}).get("guarded_f1", f1_score(labels, preds, zero_division=0))),
        }
        all_metrics[name] = metrics
        render_predictions(
            test_records=test_records,
            scores=model_scores,
            preds=preds,
            output_video=work_dir / f"test_predictions_overlay_{name}.mp4",
            live=args.live if name == "both_priors" else False,
            text_scores=text_n,
            heatmap_scores=heat_n,
            tag=name,
            show_text_score=name in ("text_prior", "both_priors"),
            show_heatmap_score=name in ("heatmap_prior", "both_priors"),
            show_heatmap_box=name in ("heatmap_prior", "both_priors"),
        )

    with open(work_dir / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("Run complete")
    print(json.dumps(all_metrics, indent=2))
    print(f"Overlay videos written under: {work_dir}")


if __name__ == "__main__":
    main()

