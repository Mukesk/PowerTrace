import pandas as pd
import numpy as np
import yaml
import joblib
import os
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Import our custom modules
import sys
sys.path.append(os.getcwd()) # Ensure we can import from local
from modules.preprocessing import DataPreprocessor
from modules.features import FeatureEngineer

class ModelTrainer:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        self.models = {}
        self.scaler = StandardScaler()
        
    def prepare_data(self, df):
        """Extracts features and scales data for training."""
        # 1. Create windows
        print("Creating windows...")
        dp = DataPreprocessor()
        # For training, let's use a larger stride to reduce redundancy and memory
        # e.g. stride = window_size
        window_size = self.config['preprocessing']['window_sizes'][1] # 60s default
        
        # Generator might be slow if we need to iterate twice (fit scaler then transform)
        # So we'll materialize features list
        
        # We need check if features already extracted to save time?
        # For this exercise, we extract on the fly
        fe = FeatureEngineer()
        
        # Use stride = 10s for training to get diverse samples but not excessive
        # Custom window generator for training with stride
        windows = []
        stride = 10 
        num_windows = (len(df) - window_size) // stride
        
        print(f"Extracting features from {num_windows} windows...")
        features_list = []
        
        # Optimize: could use parallel processing here
        for i in range(0, len(df) - window_size, stride):
            win = df.iloc[i : i + window_size].copy()
            features_list.append(fe.extract_features(win))
            
        X = pd.DataFrame(features_list)
        
        # Handle current data gaps/NaNs if any (though validations should catch)
        X = X.ffill().fillna(0)
        
        # Scale features
        print("Scaling features...")
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, X.columns.tolist()

    def train_isolation_forest(self, X):
        print("Training Isolation Forest...")
        params = self.config['model']['isolation_forest']
        clf = IsolationForest(
            n_estimators=params['n_estimators'],
            contamination=params['contamination'],
            max_features=params['max_features'],
            random_state=params['random_state'],
            n_jobs=params['n_jobs']
        )
        clf.fit(X)
        return clf

    def train_lof(self, X):
        print("Training Local Outlier Factor...")
        params = self.config['model']['lof']
        # LOF for novelty detection needs novelty=True
        clf = LocalOutlierFactor(
            n_neighbors=params['n_neighbors'],
            contamination=params['contamination'],
            novelty=True,
            n_jobs=params['n_jobs']
        )
        clf.fit(X)
        return clf

    def train_ocsvm(self, X):
        print("Training One-Class SVM...")
        params = self.config['model']['ocsvm']
        clf = OneClassSVM(
            kernel=params['kernel'],
            gamma=params['gamma'],
            nu=params['nu']
        )
        clf.fit(X)
        return clf

    def save_artifacts(self, model_name, model):
        # Save to STAGING directory to avoid overwriting live models
        base_path = self.config['training']['model_save_path']
        staging_path = os.path.join(base_path, "staging")
        os.makedirs(staging_path, exist_ok=True)
        
        # Save model
        model_path = os.path.join(staging_path, f"{model_name}.joblib")
        joblib.dump(model, model_path)
        print(f"Saved {model_name} to STAGING path: {model_path}")
        
        # Save scaler
        scaler_save_path = self.config['training']['scaler_save_path']
        # Also stage the scaler
        scaler_name = os.path.basename(scaler_save_path)
        scaler_staging_path = os.path.join(staging_path, scaler_name)
        joblib.dump(self.scaler, scaler_staging_path)
        print(f"Saved scaler to STAGING path: {scaler_staging_path}")

    def run_training_pipeline(self):
        # Load data
        data_path = self.config['data']['raw_path']
        print(f"Loading training data from {data_path}...")
        dp = DataPreprocessor()
        df = dp.load_data(data_path)
        
        if df is None:
            print("Failed to load data.")
            return

        # Prepare
        X_train, feature_names = self.prepare_data(df)
        
        # Train & Save
        iso_forest = self.train_isolation_forest(X_train)
        self.save_artifacts("isolation_forest", iso_forest)
        
        lof = self.train_lof(X_train)
        self.save_artifacts("lof", lof)
        
        ocsvm = self.train_ocsvm(X_train)
        self.save_artifacts("ocsvm", ocsvm)
        
        print("Training complete.")

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run_training_pipeline()
