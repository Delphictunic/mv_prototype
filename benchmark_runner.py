"""
Real Dataset Benchmark Suite
Train all 4 models (baseline, text prior, heatmap prior, dual prior) on real datasets
"""

import json
import numpy as np
import time
from pathlib import Path
import importlib.util
import torch
from torch.utils.data import DataLoader
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _grouped_custom_split(dataset, train_ratio: float = 0.7, seed: int = 42):
    """
    Split custom dataset by source-group (video/folder), not by frame.
    This reduces temporal near-duplicate leakage across train/test.
    """
    frame_paths = getattr(dataset, "frame_paths", None)
    labels = getattr(dataset, "labels", None)
    if frame_paths is None or labels is None:
        return None

    def group_key(path_str: str, label: int):
        p = Path(path_str)
        parts = p.parts
        if "normal_frames" in parts:
            i = parts.index("normal_frames")
            src = parts[i + 1] if i + 1 < len(parts) else p.stem.split("_")[0]
            return f"n:{src}"
        if "anomaly_frames" in parts:
            i = parts.index("anomaly_frames")
            src = parts[i + 1] if i + 1 < len(parts) else p.stem.split("_")[0]
            return f"a:{src}"
        # Fallback for image-only datasets: bucket by anomaly type + frame index range.
        stem_parts = p.stem.split("_")
        trailing_num = None
        if stem_parts and stem_parts[-1].isdigit():
            trailing_num = int(stem_parts[-1])
        if trailing_num is None:
            return f"{int(label)}:{p.parent.name}:{p.stem[:8]}"
        bucket = trailing_num // 25
        type_tag = stem_parts[1] if len(stem_parts) > 2 and stem_parts[0] == "anomaly" else p.parent.name
        return f"{int(label)}:{type_tag}:b{bucket}"

    groups = {}
    group_label = {}
    for idx, (fp, lb) in enumerate(zip(frame_paths, labels)):
        g = group_key(str(fp), int(lb))
        groups.setdefault(g, []).append(idx)
        group_label[g] = int(lb)

    rng = np.random.default_rng(seed)
    train_groups = set()
    for target_label in (0, 1):
        label_groups = [g for g in groups.keys() if group_label[g] == target_label]
        if not label_groups:
            continue
        rng.shuffle(label_groups)
        n_train_groups = max(1, int(len(label_groups) * train_ratio))
        train_groups.update(label_groups[:n_train_groups])

    train_indices = []
    test_indices = []
    for g, idxs in groups.items():
        if g in train_groups:
            train_indices.extend(idxs)
        else:
            test_indices.extend(idxs)

    if len(train_indices) == 0 or len(test_indices) == 0:
        return None
    return train_indices, test_indices


def _load_module(module_file: str, module_name: str):
    module_path = Path(__file__).parent / module_file
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_real_dataset_benchmark(dataset_name: str, dataset_dir: str, 
                               model_list: list = None, output_dir: str = None):
    """
    Run complete benchmark on real dataset
    
    Args:
        dataset_name: 'custom', 'avenue', 'ucsd', 'shanghaitech'
        dataset_dir: Path to dataset root
        model_list: Which models to train (['baseline', 'text_prior', 'heatmap_prior', 'dual_prior'])
        output_dir: Where to save results
    """
    
    if model_list is None:
        model_list = ['baseline', 'text_prior', 'heatmap_prior', 'dual_prior']
    
    if output_dir is None:
        output_dir = Path(f"./results_{dataset_name}_{int(time.time())}")
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*80)
    print(f"REAL DATASET BENCHMARK: {dataset_name.upper()}")
    print("="*80)
    print(f"Dataset: {dataset_dir}")
    print(f"Output: {output_dir}")
    print(f"Models: {', '.join(model_list)}")
    print()
    
    # Import dataset loader and models
    loader_module = _load_module("dataset_loader.py", "real_dataset_loader")
    baseline_module = _load_module("baseline_model.py", "baseline_real")
    get_dataset = loader_module.get_dataset
    BaselineAnomalyDetector = baseline_module.BaselineAnomalyDetector
    try:
        text_module = _load_module("text_prior_model.py", "text_prior_real")
        TextPriorAnomalyDetector = text_module.TextPriorAnomalyDetector
    except Exception:
        TextPriorAnomalyDetector = None
    try:
        heatmap_module = _load_module("spatial_prior_models.py", "heatmap_dual_real")
        HeatmapPriorAnomalyDetector = heatmap_module.HeatmapPriorAnomalyDetector
        DualPriorAnomalyDetector = heatmap_module.DualPriorAnomalyDetector
    except Exception:
        HeatmapPriorAnomalyDetector = None
        DualPriorAnomalyDetector = None
    
    # Load dataset
    print("Loading dataset...")
    try:
        if dataset_name.lower() == 'custom':
            dataset = get_dataset('custom', dataset_dir, extract_videos=True, skip_frames=4)
        else:
            # For avenue, ucsd, shanghaitech, try to load both train and test
            try:
                train_dataset = get_dataset(dataset_name, dataset_dir, split='train')
                test_dataset = get_dataset(dataset_name, dataset_dir, split='test')
                # Combine them
                dataset = torch.utils.data.ConcatDataset([train_dataset, test_dataset])
            except:
                # Fallback: try single split
                dataset = get_dataset(dataset_name, dataset_dir)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("\nMake sure dataset structure is correct. See dataset_loader.py for details.")
        return
    
    # Split data (custom dataset uses grouped split to avoid frame leakage).
    grouped = dataset_name.lower() == "custom" and _grouped_custom_split(dataset, train_ratio=0.7, seed=42)
    if grouped is not None:
        train_indices, test_indices = grouped
        train_dataset = torch.utils.data.Subset(dataset, train_indices)
        test_dataset = torch.utils.data.Subset(dataset, test_indices)
    else:
        train_size = int(0.7 * len(dataset))
        test_size = len(dataset) - train_size
        generator = torch.Generator().manual_seed(42)
        train_dataset, test_dataset = torch.utils.data.random_split(
            dataset, [train_size, test_size], generator=generator
        )
        train_indices = list(range(len(train_dataset)))
        test_indices = list(range(len(test_dataset)))
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"✓ Dataset loaded:")
    train_size = len(train_dataset)
    test_size = len(test_dataset)
    print(f"  Train: {train_size} samples")
    print(f"  Test: {test_size} samples")
    print()
    
    all_metrics = {}
    
    # ========== BASELINE MODEL ==========
    if 'baseline' in model_list:
        print("─"*80)
        print("1. BASELINE: Contrastive Learning + Isolation Forest")
        print("─"*80)
        try:
            start = time.time()
            
            detector = BaselineAnomalyDetector()
            print("Training projection head (this may take a while)...")
            detector.train(train_loader, epochs=3, lr=1e-3)
            
            print("Fitting Isolation Forest...")
            detector.fit_anomaly_detector(train_loader)
            
            print("Evaluating...")
            metrics = detector.evaluate(test_loader, name="Baseline")
            
            elapsed = time.time() - start
            metrics['training_time_sec'] = elapsed
            all_metrics['baseline'] = metrics
            
            print(f"⏱️  Total time: {elapsed:.1f}s")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            all_metrics['baseline'] = {"error": str(e)}
    
    # ========== TEXT PRIOR MODEL ==========
    if 'text_prior' in model_list and TextPriorAnomalyDetector:
        print("─"*80)
        print("2. TEXT PRIOR: CLIP-Based Semantic Guidance")
        print("─"*80)
        try:
            start = time.time()
            
            detector = TextPriorAnomalyDetector()
            print("Fitting detector...")
            detector.fit_detector(train_loader)
            
            print("Evaluating...")
            metrics = detector.evaluate(test_loader, name="Text Prior")
            
            elapsed = time.time() - start
            metrics['training_time_sec'] = elapsed
            all_metrics['text_prior'] = metrics
            
            print(f"⏱️  Total time: {elapsed:.1f}s")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            all_metrics['text_prior'] = {"error": str(e)}
    
    # ========== HEATMAP PRIOR MODEL ==========
    if 'heatmap_prior' in model_list and HeatmapPriorAnomalyDetector:
        print("─"*80)
        print("3. HEATMAP PRIOR: Spatial Attention & ROI Masking")
        print("─"*80)
        try:
            start = time.time()
            
            detector = HeatmapPriorAnomalyDetector(dataset_profile=dataset_name)
            print("Fitting detector...")
            detector.fit_detector(train_loader)
            
            print("Evaluating...")
            metrics = detector.evaluate(test_loader, name="Heatmap Prior")
            
            elapsed = time.time() - start
            metrics['training_time_sec'] = elapsed
            all_metrics['heatmap_prior'] = metrics
            
            print(f"⏱️  Total time: {elapsed:.1f}s")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            all_metrics['heatmap_prior'] = {"error": str(e)}
    
    # ========== DUAL PRIOR MODEL ==========
    if 'dual_prior' in model_list and DualPriorAnomalyDetector:
        print("─"*80)
        print("4. DUAL PRIOR: Text + Spatial Multi-Modal Fusion")
        print("─"*80)
        try:
            start = time.time()
            
            detector = DualPriorAnomalyDetector(dataset_profile=dataset_name)
            print("Fitting detector...")
            detector.fit_detector(train_loader)
            
            print("Evaluating...")
            metrics = detector.evaluate(test_loader, name="Dual Prior")
            
            elapsed = time.time() - start
            metrics['training_time_sec'] = elapsed
            all_metrics['dual_prior'] = metrics
            
            print(f"⏱️  Total time: {elapsed:.1f}s")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            all_metrics['dual_prior'] = {"error": str(e)}
    
    # ========== SUMMARY ==========
    print("="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print()
    
    print(f"{'Model':<30} {'AUROC':<10} {'F1':<10} {'Precision':<12} {'Recall':<10} {'Time (s)':<10}")
    print("-" * 85)
    
    valid_metrics = {k: v for k, v in all_metrics.items() if "error" not in v}
    
    for model_name, metrics in valid_metrics.items():
        time_sec = metrics.get('training_time_sec', 0)
        print(f"{metrics['model']:<30} "
              f"{metrics['auroc']:<10.4f} "
              f"{metrics['f1']:<10.4f} "
              f"{metrics['precision']:<12.4f} "
              f"{metrics['recall']:<10.4f} "
              f"{time_sec:<10.1f}")
    
    # ========== SAVE RESULTS ==========
    results = {
        "dataset": dataset_name,
        "dataset_dir": str(dataset_dir),
        "train_samples": train_size,
        "test_samples": test_size,
        "metrics": all_metrics,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    results_path = output_dir / 'results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print()
    print(f"✓ Results saved: {results_path}")
    
    # ========== GENERATE PLOTS ==========
    if valid_metrics:
        try:
            models = [all_metrics[k]['model'] for k in valid_metrics.keys()]
            aurocs = [all_metrics[k]['auroc'] for k in valid_metrics.keys()]
            f1s = [all_metrics[k]['f1'] for k in valid_metrics.keys()]
            precisions = [all_metrics[k]['precision'] for k in valid_metrics.keys()]
            recalls = [all_metrics[k]['recall'] for k in valid_metrics.keys()]
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(f'{dataset_name.upper()} Dataset - Model Comparison', 
                        fontsize=16, fontweight='bold')
            
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            
            # AUROC
            ax = axes[0, 0]
            bars = ax.bar(range(len(models)), aurocs, color=colors[:len(models)], 
                         alpha=0.7, edgecolor='black')
            ax.set_ylabel('AUROC', fontweight='bold')
            ax.set_title('Detection Accuracy', fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
            ax.set_ylim([0, 1.0])
            ax.grid(axis='y', alpha=0.3)
            for bar, val in zip(bars, aurocs):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                       ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            # F1
            ax = axes[0, 1]
            bars = ax.bar(range(len(models)), f1s, color=colors[:len(models)], 
                         alpha=0.7, edgecolor='black')
            ax.set_ylabel('F1 Score', fontweight='bold')
            ax.set_title('Balanced Performance', fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
            ax.set_ylim([0, 1.0])
            ax.grid(axis='y', alpha=0.3)
            for bar, val in zip(bars, f1s):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                       ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            # Precision vs Recall
            ax = axes[1, 0]
            x_pos = np.arange(len(models))
            width = 0.35
            bars1 = ax.bar(x_pos - width/2, precisions, width, label='Precision',
                          color='steelblue', alpha=0.7, edgecolor='black')
            bars2 = ax.bar(x_pos + width/2, recalls, width, label='Recall',
                          color='coral', alpha=0.7, edgecolor='black')
            ax.set_ylabel('Score', fontweight='bold')
            ax.set_title('Precision vs Recall', fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
            ax.legend()
            ax.set_ylim([0, 1.0])
            ax.grid(axis='y', alpha=0.3)
            
            # Training time
            ax = axes[1, 1]
            times = [all_metrics[k].get('training_time_sec', 0) for k in valid_metrics.keys()]
            bars = ax.bar(range(len(models)), times, color=colors[:len(models)],
                         alpha=0.7, edgecolor='black')
            ax.set_ylabel('Time (seconds)', fontweight='bold')
            ax.set_title('Training Time', fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
            ax.grid(axis='y', alpha=0.3)
            for bar, val in zip(bars, times):
                ax.text(bar.get_x() + bar.get_width()/2, val + 2, f'{val:.1f}s',
                       ha='center', va='bottom', fontweight='bold', fontsize=9)
            
            plt.tight_layout()
            plot_path = output_dir / 'comparison.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plots saved: {plot_path}")
            
        except Exception as e:
            print(f"⚠️  Could not generate plots: {e}")
    
    print()
    print("="*80)
    print("BENCHMARK COMPLETE")
    print("="*80)
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real Dataset Benchmark")
    parser.add_argument('--dataset', type=str, default='custom',
                       choices=['custom', 'avenue', 'ucsd', 'shanghaitech'],
                       help='Dataset name')
    parser.add_argument('--dataset-dir', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['baseline', 'text_prior', 'heatmap_prior', 'dual_prior'],
                       help='Models to train')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    results = run_real_dataset_benchmark(
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        model_list=args.models,
        output_dir=args.output_dir
    )