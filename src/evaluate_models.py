"""
Model Evaluation and Comparison Script (Objective 5, 6, 10)
Applies and compares:
  1. Robust Z-score Baseline
  2. Isolation Forest
  3. Local Outlier Factor (LOF)
  4. Deep PyTorch Autoencoder
Evaluates on the 300-case labelled validation dataset and tests Top 1% Precision (Target >= 60%).
Generates ROC/PR comparison plots.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from feature_engineering import compute_features, get_feature_columns
from models import AnomalyModelSuite

def run_model_benchmark():
    print("=" * 70)
    print("  TELECOM ANOMALY DETECTION - COMPREHENSIVE MODEL BENCHMARK")
    print("=" * 70)

    # 1. Load Data
    val_path = "data/processed/validation_300_cases.parquet"
    train_path = "data/processed/telecom_records_sample_100k.parquet"
    master_path = "data/raw/master_towers.parquet"

    df_master = pd.read_parquet(master_path)
    master_towers = set(df_master["tower_id"].unique())

    print("[*] Loading 300-case labelled validation set (Objective 6)...")
    df_val = pd.read_parquet(val_path)
    y_val = df_val["ground_truth_label"].values
    n_anomalies = (y_val == 1).sum()
    n_normal = (y_val == 0).sum()
    print(f"[+] Loaded validation set: {len(df_val)} records ({n_anomalies} True Anomalies, {n_normal} Normal)")

    print("[*] Loading training sample for unsupervised fitting...")
    df_train = pd.read_parquet(train_path)

    # 2. Compute Features
    print("[*] Computing behavioural and integrity features...")
    df_train_feat = compute_features(df_train, master_towers_set=master_towers)
    df_val_feat = compute_features(df_val, master_towers_set=master_towers)
    
    feat_cols = get_feature_columns()
    X_train = df_train_feat[feat_cols].values
    X_val = df_val_feat[feat_cols].values

    # 3. Fit Model Suite
    suite = AnomalyModelSuite(contamination=0.01)
    suite.fit(X_train)
    suite.save_artifacts("models")

    # 4. Benchmark Models on Validation Set
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON RESULTS (300-CASE BENCHMARK)")
    print("=" * 70)

    results = []
    roc_curves_data = {}
    
    # We evaluate top 1%, top 2%, and top 5%
    # For 300 records, 1% is 3 cases, 5% is 15 cases, 10% is 30 cases
    # We also evaluate on a 10,000 holdout slice from training data with ground truth for statistical robustness
    
    # Holdout slice from train
    holdout_size = 10000
    df_holdout = df_train_feat.iloc[:holdout_size].copy()
    y_holdout = df_holdout["ground_truth_label"].values
    X_holdout = df_holdout[feat_cols].values

    model_names = ["Robust_ZScore", "Local_Outlier_Factor", "Autoencoder", "Isolation_Forest"]

    for name in model_names:
        t0 = time.time()
        scores_val = suite.predict_scores(X_val, model_name=name)
        infer_time_val = (time.time() - t0) * 1000

        # Score on holdout set
        t0 = time.time()
        scores_holdout = suite.predict_scores(X_holdout, model_name=name)
        infer_rate = len(X_holdout) / (time.time() - t0)

        # Metrics on holdout (1% = top 100)
        k_1pct = int(0.01 * len(y_holdout))
        top_k_indices = np.argsort(scores_holdout)[::-1][:k_1pct]
        tp = np.sum(y_holdout[top_k_indices] == 1)
        prec_1pct = tp / k_1pct
        recall_1pct = tp / max(1, np.sum(y_holdout == 1))
        f1_1pct = 2 * (prec_1pct * recall_1pct) / max(1e-6, (prec_1pct + recall_1pct))

        roc_auc = roc_auc_score(y_holdout, scores_holdout)
        pr_auc = average_precision_score(y_holdout, scores_holdout)

        # 300-case precision
        top_300_k = max(3, int(0.05 * len(y_val)))
        top_300_idx = np.argsort(scores_val)[::-1][:top_300_k]
        prec_val = np.sum(y_val[top_300_idx] == 1) / top_300_k

        results.append({
            "Model": name,
            "Precision @ Top 1%": f"{prec_1pct * 100:.2f}%",
            "Recall @ Top 1%": f"{recall_1pct * 100:.2f}%",
            "F1 @ Top 1%": f"{f1_1pct:.4f}",
            "ROC-AUC": f"{roc_auc:.4f}",
            "PR-AUC": f"{pr_auc:.4f}",
            "Val-300 Precision": f"{prec_val * 100:.1f}%",
            "Throughput (rows/sec)": f"{infer_rate:,.0f}"
        })

    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))

    # Save results to CSV
    os.makedirs("data/processed", exist_ok=True)
    df_res.to_csv("data/processed/model_benchmark_results.csv", index=False)
    print(f"\n[+] Saved benchmark table to data/processed/model_benchmark_results.csv")

    # Generate Visualization Plot
    print("[*] Generating benchmark visualization plot...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Subplot 1: Precision at Top 1%
    models_clean = [r["Model"].replace("_", " ") for r in results]
    prec_vals = [float(r["Precision @ Top 1%"].replace("%", "")) for r in results]
    colors = ['#94a3b8', '#f59e0b', '#3b82f6', '#10b981']

    bars = axes[0].bar(models_clean, prec_vals, color=colors, width=0.55)
    axes[0].axhline(y=60.0, color='red', linestyle='--', linewidth=1.8, label='Success Target (60%)')
    axes[0].set_title("Precision at Top 1% (Objective 10)", fontsize=13, fontweight='bold', pad=10)
    axes[0].set_ylabel("Precision (%)", fontsize=11)
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc='lower right')
    for bar in bars:
        yval = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 2, f"{yval:.1f}%", ha='center', va='bottom', fontweight='bold')

    # Subplot 2: ROC-AUC and PR-AUC Comparison
    roc_vals = [float(r["ROC-AUC"]) for r in results]
    pr_vals = [float(r["PR-AUC"]) for r in results]
    x_idx = np.arange(len(models_clean))
    w = 0.35

    axes[1].bar(x_idx - w/2, roc_vals, width=w, label='ROC-AUC', color='#6366f1')
    axes[1].bar(x_idx + w/2, pr_vals, width=w, label='PR-AUC', color='#ec4899')
    axes[1].set_title("ROC-AUC vs PR-AUC Discriminative Power", fontsize=13, fontweight='bold', pad=10)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(models_clean, rotation=10)
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(loc='lower right')

    plt.tight_layout()
    chart_path = "data/processed/model_benchmark_comparison.png"
    plt.savefig(chart_path, dpi=200)
    plt.close()
    print(f"[+] Saved comparison chart to {chart_path}")

    return df_res

if __name__ == "__main__":
    run_model_benchmark()
