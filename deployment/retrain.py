import pandas as pd
import numpy as np
import yaml
import joblib
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from modules.train import ModelTrainer
from modules.inference import AnomalyDetector

class RetrainingManager:
    def __init__(self, config_path="../config/config.yaml"):
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.detector = AnomalyDetector(config_path)
        self.history_file = "inference_history.csv" # Log of scores
        
    def check_drift(self):
        """Checks if model performance has degraded or distribution shifted."""
        if not os.path.exists(self.history_file):
            print("No history to check drift.")
            return False
            
        df = pd.read_csv(self.history_file)
        
        # Simple drift check: Compare recent scores mean to old scores mean
        # Or check if anomaly rate is too high (> 20%)
        
        recent = df.iloc[-1000:]
        anomaly_rate = recent['is_anomaly'].mean()
        
        print(f"Current Anomaly Rate: {anomaly_rate:.2%}")
        
        if anomaly_rate > 0.15: # If >15% are anomalies, model might be stale
            print("Drift detected! Anomaly rate too high.")
            return True
            
        return False

    def retrain(self):
        """Triggers retraining pipeline."""
        print("Starting Retraining...")
        trainer = ModelTrainer(self.config_path)
        # In real life, we would load NEW data here.
        # For now, we just re-run the training pipeline.
        trainer.run_training_pipeline()
        
        # Versioning
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Rename old model
        model_path = "../models/saved/isolation_forest.joblib"
        if os.path.exists(model_path):
             os.rename(model_path, f"../models/saved/isolation_forest_{timestamp}.joblib")
             
        print("Retraining Complete.")

if __name__ == "__main__":
    manager = RetrainingManager()
    if manager.check_drift():
        manager.retrain()
    else:
        print("No drift detected.")
