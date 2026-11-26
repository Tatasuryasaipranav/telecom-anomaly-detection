"""
Champion Pipeline: Telecom Anomaly Detection System
All-in-One Standalone Pipeline for Production Inference & Evaluation.

Bundles:
  - Kerala Master Tower Registry cross-referencing
  - Behavioural & Integrity Feature Engineering (14 features)
  - RobustScaler normalization
  - Champion Isolation Forest (150 estimators, tuned contamination)
  - Dynamic score threshold calibration (tau = 0.680)
  - Human-Explainable Reason Code Engine (RC-TOW-01 to RC-ML-07)

Usage:
    pipeline = joblib.load("models/champion_pipeline.joblib")
    results_df = pipeline.predict_with_reasons(raw_records_df)
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

class TelecomAnomalyChampionPipeline:
    def __init__(self, contamination=0.01, n_estimators=150, random_state=42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples="auto",
            random_state=random_state,
            n_jobs=-1
        )
        self.calibrated_threshold = 0.680
        self.master_towers = set()
        self.feature_columns = [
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
        self.is_fitted = False

    def set_master_towers(self, towers_iterable):
        self.master_towers = set(towers_iterable)

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        eps = 1e-4

        # 1. Master list & Integrity flags
        if len(self.master_towers) > 0:
            df["is_unmapped_tower"] = (~df["tower_id"].isin(self.master_towers)).astype(np.float32)
        else:
            df["is_unmapped_tower"] = df["tower_id"].str.contains(
                "ROGUE|GHOST|UNREGISTERED|PIRATE|UNKNOWN", case=False, na=True
            ).astype(np.float32)

        df["is_missing_circle_code"] = (
            df["circle_code"].isna() | 
            df["circle_code"].isin(["", "MISSING", "UNKNOWN", "None"]) |
            (df["circle_code"] != "KL")
        ).astype(np.float32)

        df["is_ported_out_active"] = (
            (df["customer_status"] == "Ported-Out") & (df["total_usage_gb"] > 0.5)
        ).astype(np.float32)

        # 2. Deviations from Rolling Baseline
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

        # 3. Peer-group comparisons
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
        plan_median = df["plan_type"].map(peer_medians).fillna(20.0).astype(np.float32)
        plan_std = df["plan_type"].map(peer_stds).fillna(10.0).astype(np.float32)

        df["usage_vs_peer_median_ratio"] = np.clip(df["total_usage_gb"] / (plan_median + eps), 0.0, 60.0).astype(np.float32)
        df["usage_peer_zscore"] = np.clip((df["total_usage_gb"] - plan_median) / (plan_std + eps), -5.0, 50.0).astype(np.float32)

        # 4. Fault indicators
        df["optical_signal_degradation"] = np.clip((-22.0 - df["optical_rx_power_dbm"]), 0.0, 25.0).astype(np.float32)
        df["chronic_fault_index"] = (
            (df["complaint_count_30d"] >= 3).astype(np.float32) * 2.0 +
            (df["optical_rx_power_dbm"] < -28.0).astype(np.float32) * 2.0 +
            (df["session_drops"] > 10).astype(np.float32) * 1.5
        ).astype(np.float32)

        df["is_24h_saturated"] = ((df["active_hours"] >= 23.5) & (df["usage_to_rolling_ratio"] > 3.0)).astype(np.float32)
        df["is_suspended_with_usage"] = (
            (df["customer_status"] == "Suspended") & (df["total_usage_gb"] > 1.0)
        ).astype(np.float32)

        return df

    def fit(self, df_raw: pd.DataFrame):
        """Fits RobustScaler and Isolation Forest on raw records DataFrame."""
        print(f"[*] Fitting Champion Pipeline on {len(df_raw):,} records...")
        df_feat = self.compute_features(df_raw)
        X = df_feat[self.feature_columns].values

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True

        # Calibrate threshold to top 1% on training sample
        raw_scores = self.model.score_samples(X_scaled)
        normalized_scores = 1.0 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-6)
        self.calibrated_threshold = float(np.percentile(normalized_scores, 100 * (1.0 - self.contamination)))
        print(f"[+] Champion Pipeline fitted! Calibrated 1% Cutoff Threshold: {self.calibrated_threshold:.4f}")
        return self

    def score_samples(self, df_raw: pd.DataFrame) -> np.ndarray:
        """Returns continuous anomaly score in range [0.0, 1.0] (higher = more anomalous)."""
        df_feat = self.compute_features(df_raw)
        X = df_feat[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        raw = self.model.score_samples(X_scaled)
        scores = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-6)
        return scores.astype(np.float32)

    def predict(self, df_raw: pd.DataFrame, top_pct: float = None) -> np.ndarray:
        """Returns binary 1 (anomaly) or 0 (normal)."""
        scores = self.score_samples(df_raw)
        if top_pct is not None:
            cutoff = np.percentile(scores, 100 * (1.0 - top_pct))
            return (scores >= cutoff).astype(int)
        return (scores >= self.calibrated_threshold).astype(int)

    def predict_with_reasons(self, df_raw: pd.DataFrame, top_pct: float = None) -> pd.DataFrame:
        """
        Full inference method: scores, predicts anomalies, and attaches
        human-readable Reason Codes (RC-TOW-01 to RC-ML-07).
        """
        df_out = df_raw.copy()
        df_feat = self.compute_features(df_raw)
        scores = self.score_samples(df_raw)

        df_out["anomaly_score"] = scores
        if top_pct is not None:
            cutoff = np.percentile(scores, 100 * (1.0 - top_pct))
            df_out["is_anomaly"] = (scores >= cutoff).astype(int)
        else:
            df_out["is_anomaly"] = (scores >= self.calibrated_threshold).astype(int)

        # Merge engineered feature flags needed for reason assignment
        for col in ["is_unmapped_tower", "is_missing_circle_code", "is_ported_out_active",
                    "usage_vs_peer_median_ratio", "usage_to_rolling_ratio", "chronic_fault_index"]:
            df_out[col] = df_feat[col]

        # Attach reason codes
        reason_codes = []
        titles = []
        severities = []
        explanations = []
        actions = []

        records = df_out.to_dict(orient="records")
        for r in records:
            if r.get("is_unmapped_tower", 0) > 0.5:
                tower = r.get("tower_id", "UNKNOWN")
                reason_codes.append("RC-TOW-01")
                titles.append("Unmapped Network Node / Rogue Tower")
                severities.append("CRITICAL")
                explanations.append(f"Tower '{tower}' is not in Kerala Master Telecom Asset Registry. Possible rogue tap.")
                actions.append("Dispatch Field Ops to inspect optical splitter at OLT; verify GIS physical wiring.")
            elif r.get("is_ported_out_active", 0) > 0.5 or (str(r.get("customer_status")) == "Ported-Out" and r.get("total_usage_gb", 0) > 0.5):
                u = r.get("total_usage_gb", 0)
                reason_codes.append("RC-SUB-02")
                titles.append("Zombie Ported-Out Account with Traffic")
                severities.append("CRITICAL")
                explanations.append(f"Subscriber ported to competitor via MNP but consumed {u:.1f} GB. BRAS session failed to terminate.")
                actions.append("Immediate RADIUS session termination. Audit MNP port-out queue and recover unbilled usage.")
            elif r.get("is_missing_circle_code", 0) > 0.5:
                amt = r.get("recharge_amount", 0)
                reason_codes.append("RC-BIL-03")
                titles.append("Missing / Invalid Circle Identifier")
                severities.append("HIGH")
                explanations.append(f"Recharge transaction of Rs. {amt} is missing telecom circle 'KL'. Clearinghouse settlement failed.")
                actions.append("Route to Billing Clearinghouse queue; append circle 'KL' and reconcile GST ledger.")
            elif r.get("usage_vs_peer_median_ratio", 0) > 10.0:
                u = r.get("total_usage_gb", 0)
                rat = r.get("usage_vs_peer_median_ratio", 1.0)
                plan = r.get("plan_type", "Residential")
                reason_codes.append("RC-USG-04")
                titles.append("Plan Peer-Group Consumption Outlier")
                severities.append("HIGH")
                explanations.append(f"Subscriber consumed {u:.1f} GB ({rat:.1f}x higher than {plan} peer median). Potential commercial resale.")
                actions.append("Verify if subscriber is operating an illegal sub-ISP on residential plan. Enforce FUP policy.")
            elif r.get("usage_to_rolling_ratio", 0) > 6.0:
                u = r.get("total_usage_gb", 0)
                rat = r.get("usage_to_rolling_ratio", 1.0)
                b = r.get("rolling_avg_usage_30d", 0)
                reason_codes.append("RC-DEV-05")
                titles.append("Extreme Baseline Spike (>8x Rolling Mean)")
                severities.append("MEDIUM")
                explanations.append(f"Traffic of {u:.1f} GB is {rat:.1f}x above customer's 30d baseline ({b:.1f} GB).")
                actions.append("Contact customer via SMS/call to check for router malware/botnet or authorized event traffic.")
            elif r.get("chronic_fault_index", 0) >= 3.0:
                rx = r.get("optical_rx_power_dbm", -22.0)
                cmpl = r.get("complaint_count_30d", 0)
                reason_codes.append("RC-NET-06")
                titles.append("Chronic Physical Optical Line Degraded")
                severities.append("HIGH")
                explanations.append(f"Critical fiber attenuation ({rx:.1f} dBm) paired with {cmpl} unresolved complaints.")
                actions.append("Assign Priority-1 ticket to Linesman for OTDR optical splice check.")
            else:
                s = r.get("anomaly_score", 0.0)
                reason_codes.append("RC-ML-07")
                titles.append("Multivariate Behavioral Anomaly")
                severities.append("MEDIUM")
                explanations.append(f"Unsupervised ensemble detected multidimensional distance from normal cluster (Score: {s:.3f}).")
                actions.append("Review subscriber session logs, packet counters, and payment consistency in dashboard.")

        df_out["reason_code"] = reason_codes
        df_out["reason_title"] = titles
        df_out["severity"] = severities
        df_out["explanation"] = explanations
        df_out["recommended_action"] = actions

        # Cleanup temporary feature columns to leave output clean
        cols_to_drop = ["is_unmapped_tower", "is_missing_circle_code", "is_ported_out_active",
                        "usage_vs_peer_median_ratio", "usage_to_rolling_ratio", "chronic_fault_index"]
        df_out = df_out.drop(columns=[c for c in cols_to_drop if c in df_out.columns])

        return df_out

    def save(self, filepath="models/champion_pipeline.joblib"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"[+] Champion Pipeline successfully serialized to {filepath}!")

    @classmethod
    def load(cls, filepath="models/champion_pipeline.joblib"):
        return joblib.load(filepath)
