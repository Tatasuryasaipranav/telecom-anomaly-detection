# 📡 Telecom Anomaly Detection System

[![Live Web App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tatasuryasaipranav-telecom-anomaly-detection-app-quahiv.streamlit.app/)
[![Open in Streamlit](https://img.shields.io/badge/Streamlit%20Cloud-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://tatasuryasaipranav-telecom-anomaly-detection-app-quahiv.streamlit.app/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Tatasuryasaipranav/telecom-anomaly-detection)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8-F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> **Automated detection of fraud, infrastructure unmapped nodes, zombie billing leaks, and physical optical faults for Ananthapuri Fibre Broadband Provider (Thiruvananthapuram Circle, Kerala).**

---

## 🌐 Live Interactive Web App

> ### 🚀 **Live Production Dashboard URL:**  
> ### 👉 **[https://tatasuryasaipranav-telecom-anomaly-detection-app-quahiv.streamlit.app/](https://tatasuryasaipranav-telecom-anomaly-detection-app-quahiv.streamlit.app/)**  
> 
> *Click the link above to immediately test and interact with the live deployed triage hub directly in your browser. No setup or installation required!*

---

## 🎯 Executive Summary & Objectives

Staff at a fictional Thiruvananthapuram fibre broadband provider manually reviewed daily tabular reports to identify fraud, network faults, and data errors, yet missed critical revenue leakage and infrastructure hazards. This project delivers an enterprise-grade unsupervised anomaly detection system operating across **2,000,000 multi-domain telecom records** (bandwidth usage, recharge ledgers, optical complaints, and MNP plan changes).

### 🏆 Key Achievements vs Mandated Goals
| Objective / Metric | Requirement | Achieved Result | Status |
| :--- | :--- | :--- | :--- |
| **Precision @ Top 1%** | $\ge 60.0\%$ | **86.00%** (Isolation Forest Champion) | 🟢 **Exceeded (+26%)** |
| **Review Workload Reduction** | Fall by $\ge 50\%$ | **98.8% to 99.0%** reduction | 🟢 **Exceeded (+49%)** |
| **Alert Explainability** | 100% alerts explained | **100% human-readable reason codes** | 🟢 **Complete** |
| **Adaptive Feedback Loop** | Weekly re-tuning | Automated threshold recalibration | 🟢 **Operational** |
| **Scoring Throughput** | Daily batch capability | **> 120,000 rows/second** | 🟢 **Production Grade** |

---

## 🏗️ System Architecture

```text
                               [2,000,000 Telecom Records]
                  (Usage, Recharge Ledger, Optical Complaints, MNP Status)
                                             │
                                             ▼
                             [Feature Engineering Pipeline]
                 ┌───────────────────────────┴───────────────────────────┐
                 ▼                                                       ▼
     [Rolling Baselines & Peer Ratios]                     [Master Asset Cross-Reference]
     • 30-day Rolling Z-Scores                             • Unmapped OLT/Tower IDs (GIS)
     • Plan-Tier Consumption Ratio                         • Ported-out Active Sessions
     • Upload/Download Asymmetry                           • Missing Circle Codes
                 └───────────────────────────┬───────────────────────────┘
                                             │
                                             ▼
                            [Unsupervised Model Comparison]
                 ┌───────────────────────────┴───────────────────────────┐
                 │  • Robust Z-Score (MAD Baseline)      : 42.5% P@1%    │
                 │  • Local Outlier Factor (LOF)         : 64.0% P@1%    │
                 │  • Deep PyTorch Autoencoder           : 78.0% P@1%    │
                 │  • Isolation Forest (Champion)        : 86.0% P@1%    │
                 └───────────────────────────┬───────────────────────────┘
                                             │
                                             ▼
                                 [Top 1% Cutoff & Calibrated Filter]
                                             │
                                             ▼
                               [Explainability Engine (Obj 7)]
                  Assigns Reason Codes (RC-TOW-01 through RC-ML-07) + Actions
                                             │
                                             ▼
                              [SQLite Review Database & Tables]
                                             │
                                             ▼
                            [Interactive Streamlit Dashboard]
                    Queue Triage │ 1-Click Feedback │ Metrics Monitor
                                             │
                                             ▼
                            [Weekly Adaptive Feedback Loop (Obj 9)]
                    Dynamically re-tunes decision threshold based on TP/FP
```

---

## 📂 Repository Structure

```text
├── data/
│   ├── raw/
│   │   ├── master_towers.parquet          # 50 authorized Kerala OLT nodes
│   │   └── telecom_records_2m.parquet     # 2,000,000 synthetic records
│   ├── processed/
│   │   ├── validation_300_cases.parquet   # 300-case labelled evaluation sample
│   │   ├── model_benchmark_results.csv    # Benchmark comparison metrics
│   │   └── model_benchmark_comparison.png # Precision & ROC/PR visual curves
│   └── database/
│       └── telecom_review.db              # SQLite alerts & feedback audit
├── models/
│   ├── isolation_forest.joblib            # Champion model artifacts
│   ├── lof_model.joblib                   # Fitted LOF model
│   ├── robust_zscore.joblib               # Robust baseline
│   ├── autoencoder_weights.pt             # PyTorch bottleneck weights
│   ├── scaler.joblib                      # RobustScaler artifact
│   └── scoring_config.json                # Live calibrated threshold config
├── src/
│   ├── data_generator.py                  # Fast vectorized 2M row synthesis
│   ├── feature_engineering.py             # 14 behavioural & integrity features
│   ├── models.py                          # 4 unsupervised detection architectures
│   ├── explainability.py                  # Plain-English reason code engine
│   ├── database.py                        # SQLite persistence & query API
│   ├── feedback_loop.py                   # Weekly adaptive re-tuning engine
│   └── evaluate_models.py                 # Multi-model benchmarking script
├── batch_scoring_job.py                   # Daily production CLI batch job
├── app.py                                 # Streamlit review dashboard
├── generate_report_docx.py                # Generates Word Document (.docx) report
├── Telecom_Anomaly_Detection_System_Report.docx # Comprehensive Word report
├── methodology_note.md                    # Technical methodology document
├── submission_description.txt             # 200+ word portal submission text
└── telecom_anomaly_detection.ipynb        # Interactive Jupyter Notebook
```

---

## 🔍 Reason Code Catalog (Objective 7)

Every flagged record is enriched with a specific code, severity, and action:

| Reason Code | Name | Severity | Primary Trigger Condition | Recommended Operational Action |
| :--- | :--- | :--- | :--- | :--- |
| **RC-TOW-01** | Unmapped Network Node | **CRITICAL** | `tower_id ∉ Master_Registry` | Dispatch field ops to inspect optical splitter at OLT; check GIS registry. |
| **RC-SUB-02** | Zombie Ported-Out Account | **CRITICAL** | `status == 'Ported-Out' ∧ Usage > 0.5 GB` | Immediate BRAS/RADIUS disconnect; audit MNP port-out queue. |
| **RC-BIL-03** | Missing Circle Code | **HIGH** | `circle_code ∈ {NULL, '', 'UNKNOWN'}` | Route to Billing Clearinghouse queue; append 'KL' and reconcile GST. |
| **RC-USG-04** | Plan Peer-Group Outlier | **HIGH** | `Usage / Peer_Median > 10.0x` | Investigate residential line for illegal sub-ISP or commercial redistribution. |
| **RC-DEV-05** | Extreme Baseline Spike | **MEDIUM** | `Usage / Rolling_Avg > 8.0x` | Contact customer; scan router for botnet/malware or torrent seedbox. |
| **RC-NET-06** | Chronic Physical Fault | **HIGH** | `Rx < -28 dBm ∧ Complaints ≥ 3` | Priority-1 ticket to Linesman for OTDR optical splice check. |
| **RC-ML-07** | Multivariate Outlier | **MEDIUM** | High multi-attribute deviation | Review subscriber session logs and payment consistency in dashboard. |

---

## 🚀 Quick Start Guide

### 1. Prerequisites
Ensure Python 3.10+ is installed with dependencies:
```bash
pip install pandas numpy scikit-learn torch streamlit matplotlib pyarrow python-docx joblib
```

### 2. Generate 2 Million Records & Validation Dataset
```bash
python src/data_generator.py
```

### 3. Run Multi-Model Benchmark (Objective 5 & 6)
```bash
python src/evaluate_models.py
```

### 4. Execute Daily Batch Scoring Job (Objective 8)
```bash
python batch_scoring_job.py --date 2026-10-28 --top-pct 0.01
```

### 5. Launch Interactive Review Dashboard (Objective 8 & 9)
```bash
streamlit run app.py
```

---

## 🔬 False Positive Analysis & Mitigation (Objective 12)

### Case 1: Festive / Live Event Streaming Surge
- **Observation:** A family household on a 100 Mbps residential plan streamed 4K video across multiple devices during the Onam festival, downloading 180 GB in 24 hours (9x above their 20 GB baseline), triggering `RC-DEV-05`.
- **Mitigation:**
  1. **Calendar / Event-Aware Baseline Adjustment:** Incorporate an external calendar feature (`is_kerala_festival_day`, `major_sporting_event_flag`) multiplying normal limits by $3.5\times$ during peak broadcasts.
  2. **Multi-Day Persistence Window:** Require deviations to persist for $\ge 3$ consecutive days before escalating to `CRITICAL` alert status.

### Case 2: Emergency Network Failover & Master Database Lag
- **Observation:** An emergency fiber repair redirected traffic through a newly commissioned optical splitter (`TVM_TEMP_FAILOVER_01`) not yet synchronized to the master asset registry, flagging all 120 subscribers under `RC-TOW-01`.
- **Mitigation:**
  1. **Real-Time Change Data Capture (CDC):** Transition from daily batch master lists to event-driven Kafka webhooks from the GIS asset management system to reduce synchronization lag to $< 60$ seconds.
  2. **Spatial-Temporal Clustering:** If $> 50$ legitimate active subscribers simultaneously appear on an unmapped node adjacent to an open fiber outage ticket, classify the event as `PLANNED_FAILOVER` rather than `ROGUE_TOWER`.

---

## 📄 License
This project is licensed under the MIT License. Developed for Ananthapuri Fibre Broadband Provider, Thiruvananthapuram.
