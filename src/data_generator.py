"""
Data Generator for Telecom Anomaly Detection System
Generates 2,000,000 realistic records for Thiruvananthapuram Fibre Broadband Provider
Includes synthetic anomalies:
  1. Tower IDs not matching master list (Ghost/Rogue Towers)
  2. Ported-out subscribers still generating usage and marked active (Zombie accounts / Revenue leak)
  3. Recharge records missing circle codes
  4. Extreme behavioural deviations from rolling baselines (Bandwidth abuse / Tapping / Botnet)
  5. Peer-group outliers (Residential plan with massive commercial data volume)
  6. Chronic network complaints with service failure
Also creates a dedicated 300-case labelled validation set for precision@1% tuning.
"""

import os
import numpy as np
import pandas as pd

def get_tvm_master_towers():
    """Returns official list of 50 authorized OLT/Tower IDs in Thiruvananthapuram."""
    locations = [
        "TECH", "KAZH", "PATT", "STAT", "KOWD", "PERO", "VANC", "THAM",
        "SAST", "VELL", "CHAL", "MANA", "POOJ", "KARA", "NEMA", "ULTR",
        "KARI", "MEDC", "PANG", "VIZH"
    ]
    towers = []
    idx = 1
    for loc in locations:
        for sub in ["A", "B", "C"]:
            towers.append(f"TVM_{loc}_{sub}{idx:02d}")
            idx += 1
            if len(towers) >= 50:
                break
        if len(towers) >= 50:
            break
    return towers

def generate_telecom_data(n_rows=2000000, random_seed=42, output_dir="data/raw"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    np.random.seed(random_seed)

    print(f"[*] Generating master tower list...")
    master_towers = get_tvm_master_towers()
    df_master_towers = pd.DataFrame({"tower_id": master_towers, "status": "AUTHORIZED", "circle": "KL"})
    df_master_towers.to_parquet(os.path.join(output_dir, "master_towers.parquet"), index=False)

    print(f"[*] Generating {n_rows:,} telecom records...")
    
    # 1. Subscriber IDs (approx 100,000 unique subscribers in Thiruvananthapuram circle)
    n_subscribers = 100000
    sub_ids_pool = np.array([f"TVM-SUB-{i:06d}" for i in range(1, n_subscribers + 1)])
    sub_indices = np.random.randint(0, n_subscribers, size=n_rows)
    subscriber_ids = sub_ids_pool[sub_indices]

    # 2. Plan types and base parameters
    plans = ["Fibre_Home_Basic_40M", "Fibre_Home_Plus_100M", "Fibre_Ultra_300M", "Fibre_Biz_Gigabit_1G"]
    plan_probs = [0.45, 0.35, 0.15, 0.05]
    plan_monthly_rental = {
        "Fibre_Home_Basic_40M": 499,
        "Fibre_Home_Plus_100M": 799,
        "Fibre_Ultra_300M": 1299,
        "Fibre_Biz_Gigabit_1G": 2499
    }
    plan_usage_mean = {
        "Fibre_Home_Basic_40M": 8.0,    # GB/day
        "Fibre_Home_Plus_100M": 18.0,
        "Fibre_Ultra_300M": 40.0,
        "Fibre_Biz_Gigabit_1G": 120.0
    }
    
    plan_idx = np.random.choice(len(plans), size=n_rows, p=plan_probs)
    plan_types = np.array(plans)[plan_idx]
    
    # Base expected usage per row
    base_means = np.array([plan_usage_mean[p] for p in plans])[plan_idx]
    
    # Log-normal daily download and upload
    download_gb = np.random.lognormal(mean=np.log(base_means * 0.8), sigma=0.45, size=n_rows).astype(np.float32)
    upload_gb = np.random.lognormal(mean=np.log(base_means * 0.2), sigma=0.50, size=n_rows).astype(np.float32)
    total_usage_gb = (download_gb + upload_gb).astype(np.float32)

    # 3. Rolling Baseline (historical average and std per subscriber)
    # Most subscribers fluctuate around their mean with std ~ 20-30%
    rolling_avg_usage_30d = (base_means * np.random.uniform(0.85, 1.15, size=n_rows)).astype(np.float32)
    rolling_std_usage_30d = (rolling_avg_usage_30d * np.random.uniform(0.15, 0.35, size=n_rows)).astype(np.float32)

    # 4. Tower IDs (mostly master towers, plus unmapped rogue towers)
    valid_tower_arr = np.array(master_towers)
    tower_assigned = valid_tower_arr[np.random.randint(0, len(master_towers), size=n_rows)]
    
    # 5. Customer Status
    status_choices = ["Active", "Suspended", "Ported-Out", "Pending-KYC"]
    status_probs = [0.93, 0.04, 0.02, 0.01]
    customer_status = np.random.choice(status_choices, size=n_rows, p=status_probs)

    # 6. Recharge records & Circle code
    base_rentals = np.array([plan_monthly_rental[p] for p in plans])[plan_idx]
    recharge_amount = base_rentals + np.random.choice([0, 50, 100, 200], size=n_rows, p=[0.7, 0.15, 0.1, 0.05])
    circle_codes = np.full(n_rows, "KL", dtype=object)
    payment_modes = np.random.choice(["UPI", "NetBanking", "CreditCard", "DebitCard", "Cash_Counter"], size=n_rows, p=[0.55, 0.20, 0.15, 0.07, 0.03])

    # 7. Network Complaints & Optical Signal
    complaint_count_30d = np.random.choice([0, 1, 2, 3, 4], size=n_rows, p=[0.78, 0.14, 0.05, 0.02, 0.01]).astype(np.int8)
    optical_rx_power_dbm = np.random.normal(loc=-21.5, scale=2.5, size=n_rows).astype(np.float32)
    active_hours = np.random.uniform(4.0, 18.0, size=n_rows).astype(np.float32)
    session_drops = np.random.poisson(lam=1.2, size=n_rows).astype(np.int8)

    # Date partitions across 30 days
    days = pd.date_range(start="2026-10-01", periods=30, freq="D")
    day_indices = np.random.randint(0, 30, size=n_rows)
    record_dates = days[day_indices].strftime("%Y-%m-%d").values

    # 8. INJECT SPECIFIC ANOMALIES (approx 1.5% of total dataset = ~30,000 records)
    is_anomaly = np.zeros(n_rows, dtype=np.int8)
    anomaly_category = np.full(n_rows, "NORMAL", dtype=object)
    
    # Anomaly Type 1: Unmapped Tower / Rogue OLT ID (~6,000 rows)
    # Objective 2: "tower IDs that do not match the master list"
    idx_unmapped_tower = np.random.choice(n_rows, size=6000, replace=False)
    rogue_towers = ["TVM_ROGUE_999", "TVM_GHOST_888", "TVM_UNREGISTERED_707", "TVM_PIRATE_X01"]
    tower_assigned[idx_unmapped_tower] = np.random.choice(rogue_towers, size=len(idx_unmapped_tower))
    is_anomaly[idx_unmapped_tower] = 1
    anomaly_category[idx_unmapped_tower] = "UNMAPPED_TOWER"

    # Anomaly Type 2: Ported-out subscriber still active and generating usage (~5,000 rows)
    # Objective 2: "ported-out subscribers still marked active"
    idx_ported_active = np.random.choice(np.where(is_anomaly == 0)[0], size=5000, replace=False)
    customer_status[idx_ported_active] = "Ported-Out"
    download_gb[idx_ported_active] = np.random.uniform(25.0, 120.0, size=len(idx_ported_active))
    upload_gb[idx_ported_active] = np.random.uniform(10.0, 45.0, size=len(idx_ported_active))
    total_usage_gb[idx_ported_active] = download_gb[idx_ported_active] + upload_gb[idx_ported_active]
    is_anomaly[idx_ported_active] = 1
    anomaly_category[idx_ported_active] = "PORTED_OUT_ACTIVE"

    # Anomaly Type 3: Missing or Null Circle Codes (~5,000 rows)
    # Objective 2: "recharge records missing circle codes"
    idx_missing_circle = np.random.choice(np.where(is_anomaly == 0)[0], size=5000, replace=False)
    circle_codes[idx_missing_circle] = np.random.choice(["MISSING", None, "UNKNOWN", ""], size=len(idx_missing_circle))
    is_anomaly[idx_missing_circle] = 1
    anomaly_category[idx_missing_circle] = "MISSING_CIRCLE_CODE"

    # Anomaly Type 4: Extreme Behavioural Deviation from Rolling Baseline (~6,000 rows)
    # Sudden 8x to 25x usage spike above rolling mean (seedbox / unauthorized wifi redistribution / compromised router)
    idx_spike = np.random.choice(np.where(is_anomaly == 0)[0], size=6000, replace=False)
    spike_multipliers = np.random.uniform(8.0, 25.0, size=len(idx_spike))
    total_usage_gb[idx_spike] = (rolling_avg_usage_30d[idx_spike] * spike_multipliers).astype(np.float32)
    download_gb[idx_spike] = (total_usage_gb[idx_spike] * 0.7).astype(np.float32)
    upload_gb[idx_spike] = (total_usage_gb[idx_spike] * 0.3).astype(np.float32)
    active_hours[idx_spike] = 24.0
    is_anomaly[idx_spike] = 1
    anomaly_category[idx_spike] = "USAGE_SPIKE_DEVIATION"

    # Anomaly Type 5: Peer-group Outlier (Basic plan consuming massive enterprise bandwidth) (~5,000 rows)
    idx_peer_outlier = np.random.choice(np.where((is_anomaly == 0) & (plan_types == "Fibre_Home_Basic_40M"))[0], size=5000, replace=False)
    total_usage_gb[idx_peer_outlier] = np.random.uniform(400.0, 950.0, size=len(idx_peer_outlier)).astype(np.float32)
    download_gb[idx_peer_outlier] = total_usage_gb[idx_peer_outlier] * 0.8
    upload_gb[idx_peer_outlier] = total_usage_gb[idx_peer_outlier] * 0.2
    is_anomaly[idx_peer_outlier] = 1
    anomaly_category[idx_peer_outlier] = "PEER_GROUP_OUTLIER"

    # Anomaly Type 6: Severe Physical Fault / Chronic Complaint with degraded signal (~3,000 rows)
    idx_complaint_fault = np.random.choice(np.where(is_anomaly == 0)[0], size=3000, replace=False)
    complaint_count_30d[idx_complaint_fault] = np.random.randint(6, 12, size=len(idx_complaint_fault))
    optical_rx_power_dbm[idx_complaint_fault] = np.random.uniform(-35.0, -29.0, size=len(idx_complaint_fault))
    session_drops[idx_complaint_fault] = np.random.randint(15, 45, size=len(idx_complaint_fault))
    is_anomaly[idx_complaint_fault] = 1
    anomaly_category[idx_complaint_fault] = "CHRONIC_NETWORK_FAULT"

    # Assemble DataFrame
    print("[*] Assembling full DataFrame...")
    df = pd.DataFrame({
        "record_id": np.arange(1, n_rows + 1, dtype=np.int32),
        "record_date": record_dates,
        "subscriber_id": subscriber_ids,
        "plan_type": plan_types,
        "customer_status": customer_status,
        "tower_id": tower_assigned,
        "circle_code": circle_codes,
        "recharge_amount": recharge_amount.astype(np.int32),
        "payment_mode": payment_modes,
        "daily_download_gb": download_gb,
        "daily_upload_gb": upload_gb,
        "total_usage_gb": total_usage_gb,
        "rolling_avg_usage_30d": rolling_avg_usage_30d,
        "rolling_std_usage_30d": rolling_std_usage_30d,
        "optical_rx_power_dbm": optical_rx_power_dbm,
        "active_hours": active_hours,
        "session_drops": session_drops,
        "complaint_count_30d": complaint_count_30d,
        "ground_truth_label": is_anomaly,
        "ground_truth_category": anomaly_category
    })

    print(f"[*] Total Rows: {len(df):,}")
    print(f"[*] Anomaly Breakdown:\n{df['ground_truth_category'].value_counts()}")

    # Save to Parquet (efficient compression)
    parquet_path = os.path.join(output_dir, "telecom_records_2m.parquet")
    print(f"[*] Writing to {parquet_path}...")
    df.to_parquet(parquet_path, index=False, engine="pyarrow", compression="snappy")
    print(f"[*] Written successfully! File size: {os.path.getsize(parquet_path) / (1024*1024):.2f} MB")

    # Objective 6: Create the 300-case labelled validation dataset
    # Balanced realistic sample: exactly 50 true anomalies across categories + 250 normal records (some borderline)
    print("[*] Creating 300-case labelled validation sample (Objective 6)...")
    df_anom = df[df["ground_truth_label"] == 1].sample(n=60, random_state=42)
    df_norm = df[df["ground_truth_label"] == 0].sample(n=240, random_state=42)
    df_val_300 = pd.concat([df_anom, df_norm]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    val_path = os.path.join("data/processed", "validation_300_cases.parquet")
    df_val_300.to_parquet(val_path, index=False)
    print(f"[*] Saved 300-case validation dataset to {val_path} (Anomalies: {(df_val_300['ground_truth_label']==1).sum()}, Normal: {(df_val_300['ground_truth_label']==0).sum()})")

    # Also save a 100k fast exploration sample for interactive notebook / quick training
    sample_path = os.path.join("data/processed", "telecom_records_sample_100k.parquet")
    df.sample(n=100000, random_state=42).to_parquet(sample_path, index=False)
    print(f"[*] Saved 100k fast sample to {sample_path}")

    return df

if __name__ == "__main__":
    generate_telecom_data(n_rows=2000000)
