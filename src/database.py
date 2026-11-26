"""
Database Manager for Telecom Anomaly Review Table
SQLite implementation for review table, feedback tracking, and audit logging.
"""

import os
import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "data/database/telecom_review.db"

def init_db(db_path=DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Review Alerts Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS anomaly_review_table (
        alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
        record_id INTEGER,
        record_date TEXT,
        subscriber_id TEXT,
        plan_type TEXT,
        tower_id TEXT,
        circle_code TEXT,
        total_usage_gb REAL,
        rolling_avg_usage_30d REAL,
        anomaly_score REAL,
        reason_code TEXT,
        title TEXT,
        severity TEXT,
        explanation TEXT,
        recommended_action TEXT,
        review_status TEXT DEFAULT 'PENDING_REVIEW',
        reviewer_comments TEXT,
        reviewed_at TEXT,
        feedback_label INTEGER
    );
    """)

    # Weekly Tuning Audit Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tuning_history_table (
        tuning_id INTEGER PRIMARY KEY AUTOINCREMENT,
        tuned_at TEXT,
        score_threshold REAL,
        contamination_rate REAL,
        precision_estimate REAL,
        confirmed_true_count INTEGER,
        false_positive_count INTEGER,
        notes TEXT
    );
    """)

    conn.commit()
    conn.close()

def insert_flagged_alerts(df_flagged: pd.DataFrame, db_path=DB_PATH):
    """Inserts batch flagged records into review table."""
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    
    cols = [
        "record_id", "record_date", "subscriber_id", "plan_type", "tower_id",
        "circle_code", "total_usage_gb", "rolling_avg_usage_30d", "anomaly_score",
        "reason_code", "title", "severity", "explanation", "recommended_action"
    ]
    
    # Fill defaults if missing
    for c in cols:
        if c not in df_flagged.columns:
            df_flagged[c] = None

    df_to_insert = df_flagged[cols].copy()
    df_to_insert["review_status"] = "PENDING_REVIEW"
    df_to_insert["reviewer_comments"] = None
    df_to_insert["reviewed_at"] = None
    df_to_insert["feedback_label"] = None

    df_to_insert.to_sql("anomaly_review_table", conn, if_exists="append", index=False)
    conn.close()

def get_review_alerts(status=None, db_path=DB_PATH):
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    query = "SELECT * FROM anomaly_review_table"
    params = []
    if status and status != "ALL":
        query += " WHERE review_status = ?"
        params.append(status)
    query += " ORDER BY anomaly_score DESC"
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

def update_alert_review(alert_id, review_status, feedback_label, comments="", db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE anomaly_review_table
        SET review_status = ?, feedback_label = ?, reviewer_comments = ?, reviewed_at = ?
        WHERE alert_id = ?
    """, (review_status, feedback_label, comments, datetime.now().isoformat(), alert_id))
    conn.commit()
    conn.close()
