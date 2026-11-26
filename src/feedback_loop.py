"""
Feedback Loop & Weekly Re-tuning Engine (Objective 9 Stretch Requirement)
Collects human reviewer verifications (True Anomaly vs False Positive)
and re-tunes the decision threshold & contamination parameter weekly.
"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime

CONFIG_PATH = "models/scoring_config.json"
DB_PATH = "data/database/telecom_review.db"

def load_or_init_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            return json.load(f)
    default_config = {
        "score_threshold": 0.68,
        "target_precision": 0.60,
        "contamination": 0.01,
        "min_reviews_to_retune": 10,
        "last_retuned_at": None,
        "retuning_iteration": 0
    }
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(default_config, f, indent=4)
    return default_config

def weekly_retuning_job(db_path=DB_PATH, min_feedback=10):
    """
    Analyzes reviewer feedback from SQLite and dynamically adjusts score threshold.
    """
    config = load_or_init_config()
    conn = sqlite3.connect(db_path)
    
    query = """
    SELECT anomaly_score, feedback_label, review_status
    FROM anomaly_review_table
    WHERE feedback_label IS NOT NULL
    """
    df_fb = pd.read_sql_query(query, conn)
    
    if len(df_fb) < min_feedback:
        print(f"[!] Insufficient feedback to re-tune: {len(df_fb)}/{min_feedback} reviews. Retaining threshold: {config['score_threshold']:.3f}")
        conn.close()
        return {
            "status": "SKIPPED",
            "message": f"Only {len(df_fb)} reviews recorded. Minimum required: {min_feedback}.",
            "current_threshold": config["score_threshold"]
        }

    # Evaluate feedback performance
    true_anomalies = (df_fb["feedback_label"] == 1).sum()
    false_positives = (df_fb["feedback_label"] == 0).sum()
    current_precision = true_anomalies / max(1, len(df_fb))

    current_threshold = config["score_threshold"]
    new_threshold = current_threshold

    # Adaptive tuning logic:
    # If precision is below 60% target, raise threshold to eliminate borderline false positives
    if current_precision < config["target_precision"]:
        # Calculate score percentile among false positives
        fp_scores = df_fb[df_fb["feedback_label"] == 0]["anomaly_score"].values
        adjustment = np.percentile(fp_scores, 75) if len(fp_scores) > 0 else 0.05
        new_threshold = float(np.clip(max(current_threshold + 0.03, adjustment * 1.05), 0.50, 0.95))
        note = f"Precision ({current_precision:.1%}) below target 60%. Raised threshold from {current_threshold:.3f} to {new_threshold:.3f} to filter false alarms."
    elif current_precision > 0.85:
        # High precision, slightly lower threshold to increase recall
        new_threshold = float(np.clip(current_threshold - 0.02, 0.50, 0.95))
        note = f"High precision ({current_precision:.1%}). Relaxed threshold from {current_threshold:.3f} to {new_threshold:.3f} to detect subtle leaks."
    else:
        note = f"Optimal precision ({current_precision:.1%}) within target window [60%, 85%]. Maintained threshold at {current_threshold:.3f}."

    config["score_threshold"] = round(new_threshold, 4)
    config["last_retuned_at"] = datetime.now().isoformat()
    config["retuning_iteration"] = config.get("retuning_iteration", 0) + 1

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=4)

    # Log to tuning history audit table
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO tuning_history_table 
    (tuned_at, score_threshold, contamination_rate, precision_estimate, confirmed_true_count, false_positive_count, notes)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        new_threshold,
        config["contamination"],
        round(current_precision, 4),
        int(true_anomalies),
        int(false_positives),
        note
    ))
    conn.commit()
    conn.close()

    print(f"[+] Re-tuning complete! New Threshold: {new_threshold:.3f} | Estimated Precision: {current_precision:.1%}")
    print(f"[*] Audit Note: {note}")

    return {
        "status": "SUCCESS",
        "new_threshold": new_threshold,
        "current_precision": current_precision,
        "true_positives": true_anomalies,
        "false_positives": false_positives,
        "note": note
    }

if __name__ == "__main__":
    weekly_retuning_job()
