"""
Feature Engineering for Telecom Anomaly Detection System
Implements:
  1. Deviations from rolling baseline (rolling z-score, rolling ratio, upload/download asymmetry)
  2. Peer-group comparisons (plan-tier normalized usage, peer z-score, rental ratio)
  3. Master list integrity flags (unmapped towers, missing circle codes, ported-out zombie usage)
  4. Rare category interaction & physical fault risk indicators
"""

import os
import numpy as np
import pandas as pd

def compute_features(df: pd.DataFrame, master_towers_set: set = None) -> pd.DataFrame:
    """
    Computes behavioural, integrity, and peer-group anomaly features.
    Works on both full dataset and batch streaming partitions.
    """
    df = df.copy()

    # 1. Master List & Integrity Checks
    if master_towers_set is not None:
        df["is_unmapped_tower"] = (~df["tower_id"].isin(master_towers_set)).astype(np.float32)
    else:
        # Fallback if master set not passed
        df["is_unmapped_tower"] = df["tower_id"].str.contains("ROGUE|GHOST|UNREGISTERED|PIRATE|UNKNOWN", case=False, na=True).astype(np.float32)

    # Missing or invalid circle code
    df["is_missing_circle_code"] = (
        df["circle_code"].isna() | 
        df["circle_code"].isin(["", "MISSING", "UNKNOWN", "None"]) |
        (df["circle_code"] != "KL")
    ).astype(np.float32)

    # Ported-out subscriber still generating usage (Zombie billing anomaly)
    df["is_ported_out_active"] = (
        (df["customer_status"] == "Ported-Out") & (df["total_usage_gb"] > 0.5)
    ).astype(np.float32)

    # 2. Deviations from Rolling Baseline
    eps = 1e-4
    df["usage_deviation_rolling"] = (df["total_usage_gb"] - df["rolling_avg_usage_30d"]).astype(np.float32)
    df["usage_zscore_rolling"] = np.clip(
        (df["total_usage_gb"] - df["rolling_avg_usage_30d"]) / (df["rolling_std_usage_30d"] + eps),
        -5.0, 50.0
    ).astype(np.float32)
    df["usage_to_rolling_ratio"] = np.clip(
        df["total_usage_gb"] / (df["rolling_avg_usage_30d"] + eps),
        0.0, 50.0
    ).astype(np.float32)
    df["upload_to_download_ratio"] = np.clip(
        df["daily_upload_gb"] / (df["daily_download_gb"] + eps),
        0.0, 20.0
    ).astype(np.float32)

    # 3. Peer-group Comparisons (by plan_type)
    # Reference peer medians and IQRs for broadband tiers in Kerala
    peer_medians = {
        "Fibre_Home_Basic_40M": 8.0,
        "Fibre_Home_Plus_100M": 18.0,
        "Fibre_Ultra_300M": 40.0,
        "Fibre_Biz_Gigabit_1G": 120.0
    }
    peer_stds = {
        "Fibre_Home_Basic_40M": 4.0,
        "Fibre_Home_Plus_100M": 9.0,
        "Fibre_Ultra_300M": 20.0,
        "Fibre_Biz_Gigabit_1G": 50.0
    }
    
    plan_median_series = df["plan_type"].map(peer_medians).fillna(20.0).astype(np.float32)
    plan_std_series = df["plan_type"].map(peer_stds).fillna(10.0).astype(np.float32)

    df["usage_vs_peer_median_ratio"] = np.clip(
        df["total_usage_gb"] / (plan_median_series + eps),
        0.0, 60.0
    ).astype(np.float32)
    df["usage_peer_zscore"] = np.clip(
        (df["total_usage_gb"] - plan_median_series) / (plan_std_series + eps),
        -5.0, 50.0
    ).astype(np.float32)

    # 4. Rare Combinations & Physical Fault Risk Indicators
    # Severe optical signal attenuation (below -28 dBm is out of spec for GPON/XG-PON)
    df["optical_signal_degradation"] = np.clip(
        (-22.0 - df["optical_rx_power_dbm"]), 0.0, 25.0
    ).astype(np.float32)
    
    # Chronic network fault index
    df["chronic_fault_index"] = (
        (df["complaint_count_30d"] >= 3).astype(np.float32) * 2.0 +
        (df["optical_rx_power_dbm"] < -28.0).astype(np.float32) * 2.0 +
        (df["session_drops"] > 10).astype(np.float32) * 1.5
    ).astype(np.float32)

    # 24-hour saturation flag (commercial piracy / proxy / botnet)
    df["is_24h_saturated"] = ((df["active_hours"] >= 23.5) & (df["usage_to_rolling_ratio"] > 3.0)).astype(np.float32)

    # Suspended account with active consumption
    df["is_suspended_with_usage"] = (
        (df["customer_status"] == "Suspended") & (df["total_usage_gb"] > 1.0)
    ).astype(np.float32)

    return df

def get_feature_columns():
    """Returns the list of feature column names used for ML models."""
    return [
        "usage_zscore_rolling",
        "usage_to_rolling_ratio",
        "usage_vs_peer_median_ratio",
        "usage_peer_zscore",
        "upload_to_download_ratio",
        "optical_signal_degradation",
        "session_drops",
        "complaint_count_30d",
        "chronic_fault_index",
        "is_unmapped_tower",
        "is_missing_circle_code",
        "is_ported_out_active",
        "is_24h_saturated",
        "is_suspended_with_usage"
    ]
