"""
Explainability and Reason Code Engine for Telecom Anomaly Detection
Objective 7: Give every flagged record a reason code that a non-technical reviewer can understand.

Reason Codes:
  RC-TOW-01: Rogue / Unmapped Tower ID (Network Security & Topology Integrity)
  RC-SUB-02: Zombie Account Leak (Ported-out subscriber active usage)
  RC-BIL-03: Missing Circle Code (Billing Reconciliation Risk)
  RC-USG-04: Peer-Group Usage Outlier (Potential commercial resale / unauthorized distribution)
  RC-DEV-05: Extreme Baseline Spike (Botnet / Tapping / Heavy Leeching)
  RC-NET-06: Physical Plant Failure (Degraded optical Rx power & repeat complaints)
  RC-ML-07:  Multivariate Behavioral Outlier (Complex non-linear anomaly)
"""

import pandas as pd
import numpy as np

REASON_DEFINITIONS = {
    "RC-TOW-01": {
        "title": "Unmapped Network Node / Rogue Tower",
        "category": "INFRASTRUCTURE_SECURITY",
        "severity": "CRITICAL",
        "action": "Dispatch Field Ops to inspect optical splitter at OLT; verify physical line connection against GIS asset registry."
    },
    "RC-SUB-02": {
        "title": "Zombie Ported-Out Account with Traffic",
        "category": "REVENUE_LEAKAGE",
        "severity": "CRITICAL",
        "action": "Immediate Radius/BRAS session disconnect. Audit MNP port-out provisioning workflow and recover unbilled usage."
    },
    "RC-BIL-03": {
        "title": "Missing / Invalid Circle Identifier",
        "category": "BILLING_DATA_ERROR",
        "severity": "HIGH",
        "action": "Route transaction to Billing Clearinghouse queue. Update subscriber profile with circle 'KL' and reconcile GST."
    },
    "RC-USG-04": {
        "title": "Plan Peer-Group Consumption Outlier",
        "category": "FRAUD_OR_POLICY_ABUSE",
        "severity": "HIGH",
        "action": "Verify if subscriber is operating an illegal sub-ISP or commercial cyber cafe on residential broadband plan. Enforce FUP."
    },
    "RC-DEV-05": {
        "title": "Extreme Baseline Spike (>8x Rolling Mean)",
        "category": "BEHAVIORAL_ANOMALY",
        "severity": "MEDIUM",
        "action": "Contact customer via SMS/call to check for router malware/botnet or authorized event traffic before throttling."
    },
    "RC-NET-06": {
        "title": "Chronic Physical Optical Line Degraded",
        "category": "NETWORK_FAULT",
        "severity": "HIGH",
        "action": "Assign Priority-1 ticket to Linesman for OTDR optical splice check. Optical Rx power severely attenuated."
    },
    "RC-ML-07": {
        "title": "Multivariate Behavioral Anomaly",
        "category": "UNSUPERVISED_DETECTION",
        "severity": "MEDIUM",
        "action": "Review subscriber session logs, packet counters, and payment consistency in billing dashboard."
    }
}

def generate_reason_code_and_explanation(row: dict) -> dict:
    """
    Evaluates row attributes and assigns the primary human-readable reason code,
    explanation, severity, and action.
    """
    # 1. Check Unmapped Tower
    if row.get("is_unmapped_tower", 0) > 0.5:
        tower = row.get("tower_id", "UNKNOWN")
        return {
            "reason_code": "RC-TOW-01",
            "title": REASON_DEFINITIONS["RC-TOW-01"]["title"],
            "category": REASON_DEFINITIONS["RC-TOW-01"]["category"],
            "severity": REASON_DEFINITIONS["RC-TOW-01"]["severity"],
            "explanation": f"Tower ID '{tower}' does not exist in Kerala master telecom asset registry. Potential unapproved hardware or tap.",
            "action": REASON_DEFINITIONS["RC-TOW-01"]["action"]
        }

    # 2. Check Zombie Ported-out Account
    if row.get("is_ported_out_active", 0) > 0.5 or (str(row.get("customer_status")) == "Ported-Out" and row.get("total_usage_gb", 0) > 0.5):
        usage = row.get("total_usage_gb", 0.0)
        return {
            "reason_code": "RC-SUB-02",
            "title": REASON_DEFINITIONS["RC-SUB-02"]["title"],
            "category": REASON_DEFINITIONS["RC-SUB-02"]["category"],
            "severity": REASON_DEFINITIONS["RC-SUB-02"]["severity"],
            "explanation": f"Subscriber was ported out to another carrier but generated {usage:.1f} GB of data. Active session should have terminated.",
            "action": REASON_DEFINITIONS["RC-SUB-02"]["action"]
        }

    # 3. Check Missing Circle Code
    if row.get("is_missing_circle_code", 0) > 0.5:
        circle = row.get("circle_code", "None")
        amt = row.get("recharge_amount", 0)
        return {
            "reason_code": "RC-BIL-03",
            "title": REASON_DEFINITIONS["RC-BIL-03"]["title"],
            "category": REASON_DEFINITIONS["RC-BIL-03"]["category"],
            "severity": REASON_DEFINITIONS["RC-BIL-03"]["severity"],
            "explanation": f"Recharge of Rs. {amt} recorded with invalid/missing circle code ('{circle}'). Settlement clearing failed.",
            "action": REASON_DEFINITIONS["RC-BIL-03"]["action"]
        }

    # 4. Check Extreme Peer-group Outlier
    if row.get("usage_vs_peer_median_ratio", 0) > 10.0 or (row.get("plan_type") == "Fibre_Home_Basic_40M" and row.get("total_usage_gb", 0) > 300.0):
        usage = row.get("total_usage_gb", 0.0)
        ratio = row.get("usage_vs_peer_median_ratio", 1.0)
        plan = row.get("plan_type", "Standard")
        return {
            "reason_code": "RC-USG-04",
            "title": REASON_DEFINITIONS["RC-USG-04"]["title"],
            "category": REASON_DEFINITIONS["RC-USG-04"]["category"],
            "severity": REASON_DEFINITIONS["RC-USG-04"]["severity"],
            "explanation": f"Subscriber consumed {usage:.1f} GB ({ratio:.1f}x higher than {plan} peer median). Highly anomalous for residential tier.",
            "action": REASON_DEFINITIONS["RC-USG-04"]["action"]
        }

    # 5. Check Rolling Baseline Spike
    if row.get("usage_to_rolling_ratio", 0) > 6.0:
        usage = row.get("total_usage_gb", 0.0)
        ratio = row.get("usage_to_rolling_ratio", 1.0)
        rolling = row.get("rolling_avg_usage_30d", 0.0)
        return {
            "reason_code": "RC-DEV-05",
            "title": REASON_DEFINITIONS["RC-DEV-05"]["title"],
            "category": REASON_DEFINITIONS["RC-DEV-05"]["category"],
            "severity": REASON_DEFINITIONS["RC-DEV-05"]["severity"],
            "explanation": f"Daily traffic of {usage:.1f} GB is {ratio:.1f}x above customer's 30-day baseline ({rolling:.1f} GB).",
            "action": REASON_DEFINITIONS["RC-DEV-05"]["action"]
        }

    # 6. Check Chronic Fault / Physical Optical Attenuation
    if row.get("chronic_fault_index", 0) >= 3.0 or (row.get("complaint_count_30d", 0) >= 5 and row.get("optical_rx_power_dbm", 0) < -28.0):
        rx = row.get("optical_rx_power_dbm", -22.0)
        cmpl = row.get("complaint_count_30d", 0)
        drops = row.get("session_drops", 0)
        return {
            "reason_code": "RC-NET-06",
            "title": REASON_DEFINITIONS["RC-NET-06"]["title"],
            "category": REASON_DEFINITIONS["RC-NET-06"]["category"],
            "severity": REASON_DEFINITIONS["RC-NET-06"]["severity"],
            "explanation": f"Severe physical fiber attenuation ({rx:.1f} dBm) with {cmpl} repeat complaints and {drops} drops in 30 days.",
            "action": REASON_DEFINITIONS["RC-NET-06"]["action"]
        }

    # 7. General Multivariate Outlier
    score = row.get("anomaly_score", 0.0)
    return {
        "reason_code": "RC-ML-07",
        "title": REASON_DEFINITIONS["RC-ML-07"]["title"],
        "category": REASON_DEFINITIONS["RC-ML-07"]["category"],
        "severity": REASON_DEFINITIONS["RC-ML-07"]["severity"],
        "explanation": f"High multidimensional deviation detected across combined usage, session drop, and power indicators (Score: {score:.3f}).",
        "action": REASON_DEFINITIONS["RC-ML-07"]["action"]
    }

def annotate_flagged_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds reason_code, title, category, severity, explanation, and action to flagged DataFrame.
    """
    records = df.to_dict(orient="records")
    annotations = [generate_reason_code_and_explanation(r) for r in records]
    df_annot = pd.DataFrame(annotations, index=df.index)
    return pd.concat([df, df_annot], axis=1)
