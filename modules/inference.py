import pandas as pd
import numpy as np
import yaml
import joblib
import os
import time

# Ensure imports work from project root
import sys
sys.path.append(os.getcwd())
from modules.preprocessing import DataPreprocessor
from modules.features import FeatureEngineer
from modules.thresholding import ThresholdOptimizer

class AnomalyDetector:
    def __init__(self, config_path="config/config.yaml"):
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.model = None
        self.scaler = None
        self.fe = FeatureEngineer(config_path)
        self.to = ThresholdOptimizer(config_path)
        
        # Load artifacts immediately
        self.load_model()
        
        # Pre-compute feature stats for explanation (loaded from training data ideally)
        # For now we'll just use a placeholder or compute on the fly if needed
        self.feature_means = None
        self.feature_stds = None

    def load_model(self):
        """Loads model and scaler from disk."""
        model_path = self.config['training']['model_save_path']
        scaler_path = self.config['training']['scaler_save_path']
        
        try:
            self.model = joblib.load(os.path.join(model_path, "isolation_forest.joblib"))
            self.scaler = joblib.load(scaler_path)
            print("Model and Scaler loaded successfully.")
        except FileNotFoundError:
            print("Error: Model files not found. Please train the model first.")

    def detect_hourly(self, hourly_df):
        """
        Detects anomalies in an hourly batch of data.
        Returns: 'NORMAL' or 'ANOMALY' based on aggregation logic.
        """
        start_time = time.time()
        
        # 1. Feature Extraction (Batch)
        # We need to process windows. 
        # Assuming hourly_df is ~3600 rows.
        # Window size 60s -> ~60 windows (stride 60)
        
        window_size = self.config['preprocessing']['window_sizes'][1] # 60s
        
        # Create windows
        windows = []
        timestamps = []
        
        # Stride = window_size for coverage without overlap to be fast?
        # Or stride = 1 for max resolution?
        # Inference time < 100ms per hour implies we can't process 3600 windows.
        # Let's use stride = window_size (non-overlapping) => 60 windows.
        # Or slightly overlapping stride = 30s => 120 windows.
        stride = 30 
        
        for i in range(0, len(hourly_df) - window_size + 1, stride):
            win = hourly_df.iloc[i : i + window_size].copy()
            windows.append(win)
            timestamps.append(win['timestamp'].iloc[-1])
            
        if not windows:
            return 'NORMAL', 0.0, {}

        # Extract features
        features_list = [self.fe.extract_features(w) for w in windows]
        feature_df = pd.DataFrame(features_list)
        
        # Scale
        X_scaled = self.scaler.transform(feature_df)
        
        # Score
        scores = self.to.calculate_scores(self.model, X_scaled)
        
        # Threshold (hardcoded or loaded)
        # Optimized for Recall under 5% FPR constraint
        threshold = 0.08
        
        raw_anomalies, _ = self.to.apply_threshold(scores, threshold)
        
        # Aggregation: count anomalies
        anomaly_count = np.sum(raw_anomalies)
        agg_threshold = self.config['thresholding']['aggregation_threshold']
        
        is_anomaly = anomaly_count >= agg_threshold
        result = 'ANOMALY' if is_anomaly else 'NORMAL'
        
        latency = (time.time() - start_time) * 1000
        
        details = {
            "anomaly_count": int(anomaly_count),
            "total_windows": len(windows),
            "latency_ms": latency,
            "scores": scores.tolist()
        }
        
        return result, float(np.mean(scores)), details

    def get_anomaly_score(self, hourly_df):
        """Returns the average anomaly score for the hour."""
        _, score, _ = self.detect_hourly(hourly_df)
        return score

    def explain_anomaly(self, feature_vector):
        """
        Explains which features contributed most to the anomaly.
        feature_vector: dictionary or single row DataFrame
        """
        # Heuristic: Z-score relative to expected mean/std
        # Note: self.scaler.mean_ and self.scaler.scale_ are available
        
        if isinstance(feature_vector, dict):
            vec = np.array([list(feature_vector.values())])
            cols = list(feature_vector.keys())
        else:
            vec = feature_vector.values
            cols = feature_vector.columns.tolist()
            
        # Transform using scaler to get Z-scores roughly
        vec_scaled = self.scaler.transform(pd.DataFrame(vec, columns=cols))
        
        # Find absolute largest Z-scores
        z_scores = vec_scaled[0]
        imp_indices = np.argsort(np.abs(z_scores))[::-1]
        
        explanation = []
        for i in imp_indices[:3]: # Top 3 features
            explanation.append({
                "feature": cols[i],
                "value": vec[0][i],
                "z_score": z_scores[i]
            })
            
        return explanation

if __name__ == "__main__":
    detector = AnomalyDetector()
    
    # Create dummy hourly data
    dg = DataGenerator()
    normal_df = dg.generate_normal_data(days=1).iloc[:3600]
    
    print("Testing Normal Data...")
    res, score, det = detector.detect_hourly(normal_df)
    print(f"Result: {res}, Score: {score:.4f}, Latency: {det['latency_ms']:.2f}ms")
    
    # Create anomaly data
    anom_df = normal_df.copy()
    anom_df['current_A'] *= 5 # Massive spike
    
    print("\nTesting Anomaly Data...")
    res, score, det = detector.detect_hourly(anom_df)
    print(f"Result: {res}, Score: {score:.4f}, Latency: {det['latency_ms']:.2f}ms")
    
    if res == 'ANOMALY':
        # Explain the first window
        # For demo, just reuse the first window of anom_df
        win = anom_df.iloc[:60]
        feats = detector.fe.extract_features(win)
        explanation = detector.explain_anomaly(feats)
        print("Explanation:", explanation)
