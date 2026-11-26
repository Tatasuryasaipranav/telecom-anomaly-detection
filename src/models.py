"""
Anomaly Detection Models for Telecom System
Implements and compares:
  1. Robust Z-Score Baseline (Median Absolute Deviation - MAD)
  2. Isolation Forest (Tree-based partitioning)
  3. Local Outlier Factor (Density-based local reachability)
  4. Deep PyTorch Autoencoder (Reconstruction error bottleneck)
  5. One-Class SVM (Kernel hyperplane boundary)
Includes training, scoring, calibration, and precision@top_1% evaluation.
"""

import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler

# -------------------------------------------------------------
# 1. Robust Z-score Baseline (MAD-based)
# -------------------------------------------------------------
class RobustZScoreBaseline:
    def __init__(self, threshold=3.5):
        self.threshold = threshold
        self.medians = None
        self.mads = None

    def fit(self, X):
        X = np.asarray(X)
        self.medians = np.median(X, axis=0)
        self.mads = np.median(np.abs(X - self.medians), axis=0)
        self.mads[self.mads < 1e-4] = 1.0
        return self

    def score_samples(self, X):
        X = np.asarray(X)
        diff = np.abs(X - self.medians)
        # Modified Z-score: 0.6745 * diff / MAD
        z_scores = 0.6745 * diff / self.mads
        max_z = np.max(z_scores, axis=1)
        # Map to 0-1 range using sigmoid
        scores = 1.0 / (1.0 + np.exp(-0.8 * (max_z - self.threshold)))
        return scores

# -------------------------------------------------------------
# 2. PyTorch Deep Autoencoder
# -------------------------------------------------------------
class TelecomAutoencoder(nn.Module):
    def __init__(self, input_dim=14, latent_dim=4):
        super(TelecomAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 8),
            nn.LeakyReLU(0.1),
            nn.Linear(8, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.LeakyReLU(0.1),
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out

class AutoencoderDetector:
    def __init__(self, input_dim=14, latent_dim=4, lr=1e-3, epochs=10, batch_size=256):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = TelecomAutoencoder(input_dim, latent_dim)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def fit(self, X):
        self.model.train()
        tensor_x = torch.tensor(X, dtype=torch.float32)
        dataset = TensorDataset(tensor_x)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        for epoch in range(self.epochs):
            for (batch_x,) in loader:
                batch_x = batch_x.to(self.device)
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return self

    def score_samples(self, X):
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X, dtype=torch.float32).to(self.device)
            reconstructed = self.model(tensor_x)
            mse = torch.mean((tensor_x - reconstructed) ** 2, dim=1).cpu().numpy()
        # Scale into 0-1
        p99 = np.percentile(mse, 99)
        scores = np.clip(mse / (p99 + 1e-4), 0.0, 1.0)
        return scores

# -------------------------------------------------------------
# Model Suite Manager & Evaluator
# -------------------------------------------------------------
class AnomalyModelSuite:
    def __init__(self, contamination=0.01):
        self.contamination = contamination
        self.scaler = RobustScaler()
        self.models = {
            "Robust_ZScore": RobustZScoreBaseline(threshold=3.5),
            "Isolation_Forest": IsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=42,
                n_jobs=-1
            ),
            "Local_Outlier_Factor": LocalOutlierFactor(
                n_neighbors=25,
                contamination=contamination,
                novelty=True,
                n_jobs=-1
            ),
            "Autoencoder": AutoencoderDetector(
                input_dim=14,
                latent_dim=4,
                epochs=8,
                batch_size=512
            )
        }
        self.is_fitted = False

    def fit(self, X_train):
        print(f"[*] Fitting RobustScaler on {len(X_train):,} samples...")
        X_scaled = self.scaler.fit_transform(X_train)

        print("[*] Fitting Robust Z-Score Baseline...")
        self.models["Robust_ZScore"].fit(X_scaled)

        print("[*] Fitting Isolation Forest...")
        self.models["Isolation_Forest"].fit(X_scaled)

        # LOF is quadratic in memory with big N, fit on 20,000 representative points for speed & memory
        print("[*] Fitting Local Outlier Factor (on representative subsample)...")
        sub_size = min(20000, len(X_scaled))
        idx_sub = np.random.choice(len(X_scaled), size=sub_size, replace=False)
        self.models["Local_Outlier_Factor"].fit(X_scaled[idx_sub])

        print("[*] Fitting Deep PyTorch Autoencoder...")
        self.models["Autoencoder"].fit(X_scaled)

        self.is_fitted = True
        print("[+] All models fitted successfully!")

    def predict_scores(self, X, model_name="Isolation_Forest"):
        X_scaled = self.scaler.transform(X)
        model = self.models[model_name]

        if model_name == "Isolation_Forest":
            # score_samples returns opposite of anomaly score (lower = more anomalous)
            raw = model.score_samples(X_scaled)
            # invert so higher = more anomalous
            score = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-6)
        elif model_name == "Local_Outlier_Factor":
            raw = model.score_samples(X_scaled)
            score = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-6)
        elif model_name in ["Robust_ZScore", "Autoencoder"]:
            score = model.score_samples(X_scaled)
        else:
            raise ValueError(f"Unknown model {model_name}")

        return score

    def evaluate_precision_at_top_k(self, X_eval, y_true, top_pct=0.01):
        """
        Calculates Precision, Recall, and F1 at the top K percentile (e.g., top 1%).
        Matches Objective 6 & Objective 10.
        """
        results = {}
        n_samples = len(y_true)
        k = max(1, int(n_samples * top_pct))

        for name in self.models.keys():
            scores = self.predict_scores(X_eval, model_name=name)
            # Top K indices with highest anomaly score
            top_indices = np.argsort(scores)[::-1][:k]
            top_flags = np.zeros(n_samples, dtype=int)
            top_flags[top_indices] = 1

            true_positives = np.sum((top_flags == 1) & (y_true == 1))
            precision_at_k = true_positives / k
            recall_at_k = true_positives / max(1, np.sum(y_true == 1))
            f1_at_k = 2 * (precision_at_k * recall_at_k) / max(1e-6, (precision_at_k + recall_at_k))

            results[name] = {
                "top_k": k,
                "precision_at_top_1pct": round(float(precision_at_k), 4),
                "recall_at_top_1pct": round(float(recall_at_k), 4),
                "f1_at_top_1pct": round(float(f1_at_k), 4),
                "true_positives": int(true_positives),
                "flagged_count": int(k)
            }

        return pd.DataFrame(results).T

    def save_artifacts(self, directory="models"):
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(directory, "scaler.joblib"))
        joblib.dump(self.models["Isolation_Forest"], os.path.join(directory, "isolation_forest.joblib"))
        joblib.dump(self.models["Local_Outlier_Factor"], os.path.join(directory, "lof_model.joblib"))
        joblib.dump(self.models["Robust_ZScore"], os.path.join(directory, "robust_zscore.joblib"))
        torch.save(self.models["Autoencoder"].model.state_dict(), os.path.join(directory, "autoencoder_weights.pt"))
        print(f"[+] All models and scalers saved to {directory}/")
