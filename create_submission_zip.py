"""
Package Champion Deliverables into a Single Distribution ZIP Archive
"""

import os
import zipfile

def create_zip(zip_name="telecom_anomaly_detection_champion_submission.zip"):
    files_to_include = [
        "Telecom_Anomaly_Detection_System_Report.docx",
        "telecom_anomaly_detection.ipynb",
        "methodology_note.md",
        "submission_description.txt",
        "README.md",
        "batch_scoring_job.py",
        "app.py",
        "test_champion_model.py",
        "train_and_export_champion.py",
        "data/processed/model_benchmark_results.csv",
        "data/processed/model_benchmark_comparison.png",
        "data/processed/validation_300_cases.parquet",
        "data/raw/master_towers.parquet",
        "models/champion_pipeline.joblib",
        "models/champion_model.joblib",
        "models/scaler.joblib",
        "models/scoring_config.json",
        "src/champion_pipeline.py",
        "src/feature_engineering.py",
        "src/explainability.py",
        "src/database.py",
        "src/feedback_loop.py",
        "src/models.py",
        "src/evaluate_models.py"
    ]

    print(f"[*] Packaging {len(files_to_include)} deliverables into {zip_name}...")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
        for f in files_to_include:
            if os.path.exists(f):
                zipf.write(f, arcname=f)
                print(f"  + Added: {f}")
            else:
                print(f"  - Skipped (not found yet): {f}")

    sz_mb = os.path.getsize(zip_name) / (1024 * 1024)
    print(f"[+] Zip package created successfully: {zip_name} ({sz_mb:.2f} MB)")
    return zip_name

if __name__ == "__main__":
    create_zip()
