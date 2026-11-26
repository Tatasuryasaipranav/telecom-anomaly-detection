"""
Daily Batch Scoring Job for Telecom Anomaly Detection System (Objective 8)
Processes daily subscriber partitions, calculates behavioural features,
applies fitted unsupervised anomaly detection models, flags the top 1% outliers,
attaches human-readable reason codes, and writes alerts to SQLite review table.

Usage:
    python batch_scoring_job.py [--date YYYY-MM-DD] [--top-pct 0.01] [--batch-size 50000]
"""

import os
import sys
import time
import argparse
import joblib
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.feature_engineering import compute_features, get_feature_columns
from src.explainability import annotate_flagged_records
from src.database import insert_flagged_alerts, init_db
from src.feedback_loop import load_or_init_config
from src.models import AnomalyModelSuite

def run_batch_scoring(
    data_path="data/raw/telecom_records_2m.parquet",
    master_towers_path="data/raw/master_towers.parquet",
    target_date="2026-10-28",
    batch_size=50000,
    top_pct=0.01,
    db_path="data/database/telecom_review.db"
):
    start_time = time.time()
    print("=" * 70)
    print("  ANANTHAPURI FIBRE BROADBAND - DAILY BATCH ANOMALY SCORING JOB")
    print("=" * 70)
    print(f"[*] Target Partition Date: {target_date}")
    print(f"[*] Input Source: {data_path}")
    print(f"[*] Output Review DB: {db_path}")

    init_db(db_path)
    config = load_or_init_config()
    score_threshold = config.get("score_threshold", 0.68)
    print(f"[*] Dynamic Calibrated Threshold: {score_threshold:.3f}")

    # 1. Load Master Tower Registry
    print("[*] Loading master telecom asset registry...")
    df_master = pd.read_parquet(master_towers_path)
    master_towers_set = set(df_master["tower_id"].unique())
    print(f"[+] Loaded {len(master_towers_set)} authorized towers in Kerala circle.")

    # 2. Read Daily Batch Partition
    print(f"[*] Reading data partition for date {target_date}...")
    df_raw = pd.read_parquet(data_path)
    
    # Filter by date if present, or take sample partition
    if "record_date" in df_raw.columns and target_date in df_raw["record_date"].values:
        df_batch = df_raw[df_raw["record_date"] == target_date].copy()
    else:
        df_batch = df_raw.head(batch_size).copy()

    total_scanned = len(df_batch)
    print(f"[+] Scanned {total_scanned:,} daily subscriber transactions.")

    # 3. Feature Engineering
    print("[*] Computing behavioural and integrity features...")
    df_feat = compute_features(df_batch, master_towers_set=master_towers_set)
    feat_cols = get_feature_columns()
    X = df_feat[feat_cols].values

    # 4. Load or Train Model Suite
    model_suite_path = "models/isolation_forest.joblib"
    scaler_path = "models/scaler.joblib"

    if os.path.exists(model_suite_path) and os.path.exists(scaler_path):
        print("[*] Loading pre-trained Isolation Forest and Scaler...")
        scaler = joblib.load(scaler_path)
        iforest = joblib.load(model_suite_path)
        X_scaled = scaler.transform(X)
        raw_scores = iforest.score_samples(X_scaled)
        # Normalize: higher = more anomalous
        scores = 1.0 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-6)
    else:
        print("[!] Pre-trained model not found. Training AnomalyModelSuite on sample...")
        suite = AnomalyModelSuite(contamination=top_pct)
        # Use 50k sample for fast robust fitting
        suite.fit(X[:min(50000, len(X))])
        suite.save_artifacts("models")
        scores = suite.predict_scores(X, model_name="Isolation_Forest")

    df_feat["anomaly_score"] = scores.astype(np.float32)

    # 5. Determine Cutoff and Flag Top Anomalies (Objective 6 & 10)
    # Cutoff by top 1% or dynamic threshold
    top_k = max(1, int(total_scanned * top_pct))
    threshold_cutoff = np.percentile(scores, 100 * (1.0 - top_pct))
    
    # Combined filter: in top 1% OR score exceeds strict calibrated threshold
    is_flagged = (scores >= threshold_cutoff) | (scores >= score_threshold)
    df_flagged = df_feat[is_flagged].copy()
    df_flagged = df_flagged.sort_values(by="anomaly_score", ascending=False)

    flagged_count = len(df_flagged)
    alert_rate = (flagged_count / total_scanned) * 100

    print(f"[+] Flagged Alerts: {flagged_count:,} out of {total_scanned:,} ({alert_rate:.2f}% alert rate)")

    # 6. Annotate with Human-Readable Reason Codes (Objective 7)
    print("[*] Attaching human-readable reason codes and actionable triage recommendations...")
    df_flagged_annotated = annotate_flagged_records(df_flagged)

    # 7. Write to SQLite Review Database
    print(f"[*] Writing {flagged_count:,} records to review table...")
    insert_flagged_alerts(df_flagged_annotated, db_path=db_path)
    print(f"[+] Written to SQLite table 'anomaly_review_table' in {db_path} successfully!")

    # 8. Summary Breakdown
    elapsed = time.time() - start_time
    print("-" * 70)
    print("BATCH EXECUTION REPORT:")
    print(f"  • Total Records Scanned: {total_scanned:,}")
    print(f"  • Flagged Alerts:        {flagged_count:,} ({alert_rate:.2f}%)")
    print(f"  • Top 1% Score Cutoff:   {threshold_cutoff:.4f}")
    print(f"  • Execution Time:        {elapsed:.2f} seconds")
    print("\nREASON CODE DISTRIBUTION:")
    reason_counts = df_flagged_annotated["reason_code"].value_counts()
    for code, cnt in reason_counts.items():
        title = df_flagged_annotated[df_flagged_annotated["reason_code"] == code]["title"].iloc[0]
        print(f"  [{code}] {title:<40} : {cnt:,} cases ({cnt/flagged_count*100:.1f}%)")
    print("-" * 70)

    return df_flagged_annotated

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily Batch Anomaly Scoring Job")
    parser.add_argument("--date", type=str, default="2026-10-28", help="Target partition date (YYYY-MM-DD)")
    parser.add_argument("--top-pct", type=float, default=0.01, help="Top anomaly percentile cutoff (default 0.01 = 1%)")
    parser.add_argument("--batch-size", type=int, default=65000, help="Batch size if date not partitioned")
    args = parser.parse_args()

    run_batch_scoring(
        target_date=args.date,
        top_pct=args.top_pct,
        batch_size=args.batch_size
    )
