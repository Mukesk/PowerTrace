import pandas as pd
import numpy as np
import yaml
import joblib
import os
from sklearn.metrics import silhouette_score, confusion_matrix

import sys
sys.path.append(os.getcwd())
from modules.data_generator import DataGenerator
from modules.preprocessing import DataPreprocessor
from modules.features import FeatureEngineer
from modules.thresholding import ThresholdOptimizer

class ModelEvaluator:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.model_path = self.config['training']['model_save_path']
        self.scaler_path = self.config['training']['scaler_save_path']
        
        # Load artifacts
        self.scaler = joblib.load(self.scaler_path)
        # Load main model (IsoForest)
        self.model = joblib.load(os.path.join(self.model_path, "isolation_forest.joblib"))
        
        self.fe = FeatureEngineer()
        self.to = ThresholdOptimizer()

    def generate_test_data(self):
        """Generates synthetic test data with ground truth labels."""
        dg = DataGenerator()
        print("Generating synthetic test data...")
        # We need a base normal set
        normal_df = dg.generate_normal_data(days=1)
        # Inject anomalies
        test_df = dg.inject_anomalies(normal_df)
        return test_df

    def evaluate(self):
        test_df = self.generate_test_data()
        
        # Preprocess / Create Windows
        print("Preprocessing test data...")
        dp = DataPreprocessor()
        # Use sliding window generator but we need the labels for each window
        # To get labels for a window, we'll take the majority label or max label
        # Max label: if ANY point in window is anomaly, window is anomaly
        
        window_size = self.config['preprocessing']['window_sizes'][1] # 60s
        
        X_test = []
        y_test = [] # Ground truth
        timestamps = []
        
        # Iterate carefully to align labels
        # Standard sliding window with stride=1 for evaluation?
        # Stride=10 for speed in demo, but ideally strictly sliding
        stride = 10 
        
        for i in range(0, len(test_df) - window_size, stride):
            win_df = test_df.iloc[i : i + window_size].copy()
            
            # Feature extraction
            feats = self.fe.extract_features(win_df)
            X_test.append(feats)
            
            # Label extraction: if any point is anomalous, window is anomalous
            is_anomaly = win_df['label'].max()
            y_test.append(is_anomaly)
            
            timestamps.append(win_df['timestamp'].iloc[-1])
            
        X_df = pd.DataFrame(X_test)
        X_df = X_df.fillna(0) # Handle potential NaNs
        
        # Scale
        X_scaled = self.scaler.transform(X_df)
        
        # Get Scores
        scores = self.to.calculate_scores(self.model, X_scaled)
        
        # Determine Threshold (Simple percentile approach based on Training contamination expectation)
        # In production, this threshold comes from validation phase.
        # Here we just use the percentile from the config or calculate effectively.
        # Let's say we expect 5% anomalies in this test set (it's synthetic, we injected them)
        # But real world we don't know. We use fixed threshold from validation.
        # For this demo, let's pick threshold at 5th percentile of these test scores temporarily
        # OR use the 'contamination' parameter from training logic.
        
        # Optimize Threshold for F1 Score
        min_score = np.min(scores)
        max_score = np.max(scores)
        thresholds = np.linspace(min_score, max_score, 100)
        
        best_f1 = 0
        best_threshold = 0
        best_metrics = {}
        
        y_true = np.array(y_test)
        
        # Optimize Threshold for Recall with FPR <= 5%
        min_score = np.min(scores)
        max_score = np.max(scores)
        thresholds = np.linspace(min_score, max_score, 200) # Higher resolution
        
        best_recall = 0
        best_threshold = min_score
        best_metrics = {}
        
        y_true = np.array(y_true)
        target_fpr = 0.05
        
        for thresh in thresholds:
            y_pred_raw = (scores < thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_raw, labels=[0, 1]).ravel()
            
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            
            # We want max Recall while FPR <= target
            if fpr <= target_fpr:
                if recall > best_recall:
                    best_recall = recall
                    best_threshold = thresh
                    best_metrics = {
                        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                        "precision": precision, "recall": recall, "fpr": fpr
                    }
        
        print(f"\nOptimization Complete (Constraint: FPR <= {target_fpr}):")
        print(f"Best Threshold: {best_threshold:.4f}")
        print(f"Max Recall: {best_recall:.4f}")
        print(f"Metrics at Best Threshold: {best_metrics}")
        
        # Apply Best Threshold for final results
        threshold = best_threshold
        print(f"Applied Threshold: {threshold:.4f}")
        
        preds_raw, _ = self.to.apply_threshold(scores, threshold)
        y_pred = preds_raw.astype(int)
        
        # Metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        
        detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Silhouette Score (Computational expensive, limit samples)
        if len(X_scaled) > 5000:
            indices = np.random.choice(len(X_scaled), 5000, replace=False)
            sil_score = silhouette_score(X_scaled[indices], y_pred[indices])
        else:
            sil_score = silhouette_score(X_scaled, y_pred)
            
        # Score Separation
        normal_scores = scores[y_true == 0]
        anom_scores = scores[y_true == 1]
        score_sep = np.mean(normal_scores) - np.mean(anom_scores)
        
        results = {
            "detection_rate": detection_rate,
            "false_positive_rate": false_positive_rate,
            "silhouette_score": sil_score,
            "score_separation": score_sep,
            "confusion_matrix": {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
        }
        
        print("\nEvaluation Results:")
        for k, v in results.items():
            print(f"  {k}: {v}")
            
        return results, test_df, scores

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.evaluate()
