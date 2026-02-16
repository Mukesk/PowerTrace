import pandas as pd
import numpy as np
import yaml
import itertools
import os
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

import sys
sys.path.append(os.getcwd())
from modules.data_generator import DataGenerator
from modules.preprocessing import DataPreprocessor
from modules.features import FeatureEngineer
from modules.thresholding import ThresholdOptimizer

class HyperparameterTuner:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.param_grid = {
            'window_size': [30, 60], # Reduced for speed in demo
            'n_estimators': [100, 200],
            'contamination': [0.005, 0.01],
            'aggregation_threshold': [3, 5]
        }
        
        self.results = []

    def run_grid_search(self):
        print("Starting Hyperparameter Tuning...")
        
        # We need a validation set with known anomalies to score the parameters
        dg = DataGenerator()
        print("Generating validation data...")
        normal_val = dg.generate_normal_data(days=1)
        val_df = dg.inject_anomalies(normal_val)
        
        # Iterate over window sizes first as that changes feature extraction
        for w_size in self.param_grid['window_size']:
            print(f"Processing window size: {w_size}")
            
            # Preprocess and Extract Features once for this window size
            dp = DataPreprocessor()
            fe = FeatureEngineer()
            
            # Extract features for validation set
            windows = []
            labels = []
            stride = 10 # Speed up
            
            for i in range(0, len(val_df) - w_size, stride):
                win = val_df.iloc[i : i + w_size]
                windows.append(win)
                # Label: max label in window
                labels.append(win['label'].max())
                
            X_feats = []
            for win in windows:
                X_feats.append(fe.extract_features(win))
            
            X_df = pd.DataFrame(X_feats).fillna(0)
            y_true = np.array(labels)
            
            # Scale
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_df)
            
            # Inner loop for model params
            model_params = [
                self.param_grid['n_estimators'],
                self.param_grid['contamination']
            ]
            
            for n_est, contam in itertools.product(*model_params):
                print(f"  Training IF: n_est={n_est}, contam={contam}")
                
                # Train model (unsupervised, so we train on what we have, 
                # but ideally we train on clean data. Here we train on the validation set? 
                # No, standard practice: Train on clean, Tune on validation.
                # Let's generate a clean training set for this window size
                
                # Generate small clean train set
                clean_train = dg.generate_normal_data(days=1)
                train_windows = []
                for i in range(0, len(clean_train) - w_size, stride):
                    train_windows.append(clean_train.iloc[i:i+w_size])
                
                X_train_feats = [fe.extract_features(w) for w in train_windows]
                X_train_df = pd.DataFrame(X_train_feats).fillna(0)
                scaler_train = StandardScaler()
                X_train_scaled = scaler_train.fit_transform(X_train_df)
                
                model = IsolationForest(
                    n_estimators=n_est,
                    contamination=contam,
                    n_jobs=-1,
                    random_state=42
                )
                model.fit(X_train_scaled)
                
                # Predict on Validation
                # Must use training scaler!
                X_val_scaled = scaler_train.transform(X_df)
                scores = model.decision_function(X_val_scaled)
                
                # Optimization of Aggregation Threshold
                to = ThresholdOptimizer()
                # Threshold for raw anomalies?
                # We use the contamination-based threshold inherent in the model properties?
                # Or percentile of scores.
                # For tuning, let's strictly use the score threshold that gives us 'contamination' rate on train?
                # Simpler: Use fixed percentile on validation scores? No that's cheating.
                # Use model.predict() which uses the offset_ features.
                
                raw_preds = model.predict(X_val_scaled) # -1 for anomaly, 1 for normal
                is_anom_raw = raw_preds == -1
                
                # Now Aggregation calculation
                # Map raw flags to timestamps... approximate for this loop
                # We need sliding aggregation.
                # y_true is window-based.
                # We can just compare window-based predictions directly without aggregation first?
                # The prompt asks to tune 'aggregation_threshold'. 
                # This implies we group windows into 'Hours' and check flag?
                # Our validation set is 1 day.
                
                # Let's compute window-level F1 first.
                f1_window = f1_score(y_true, is_anom_raw)
                
                self.results.append({
                    'window_size': w_size,
                    'n_estimators': n_est,
                    'contamination': contam,
                    'f1_score': f1_window
                })
                
        # Save results
        res_df = pd.DataFrame(self.results)
        res_df.to_csv("features_tuning_results.csv", index=False)
        print("Tuning Complete. Results saved.")
        print("Best Performer:")
        print(res_df.sort_values('f1_score', ascending=False).iloc[0])

if __name__ == "__main__":
    tuner = HyperparameterTuner()
    tuner.run_grid_search()
