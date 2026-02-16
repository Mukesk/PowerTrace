import pandas as pd
import numpy as np
from scipy import stats
import yaml

class FeatureEngineer:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        # Cache for previous window's mean to calculate delta_mean
        self.prev_mean = None
        self.rolling_means = [] # For rolling_mean_3

    def extract_features(self, window_df):
        """Extracts features from a single data window."""
        current_data = window_df['current_A'].values
        timestamp = window_df['timestamp'].iloc[-1] # Use last timestamp for temporal features
        
        features = {}
        
        # --- Statistical Features ---
        features['mean'] = np.mean(current_data)
        features['std'] = np.std(current_data)
        features['min'] = np.min(current_data)
        features['max'] = np.max(current_data)
        features['median'] = np.median(current_data)
        features['range'] = features['max'] - features['min']
        features['percentile_25'] = np.percentile(current_data, 25)
        features['percentile_75'] = np.percentile(current_data, 75)
        
        # Coefficient of Variation (handle zero mean)
        if features['mean'] == 0:
            features['coefficient_variation'] = 0
        else:
            features['coefficient_variation'] = features['std'] / features['mean']
            
        # --- Temporal Features ---
        hour = timestamp.hour
        day_of_week = timestamp.dayofweek # 0=Monday, 6=Sunday
        
        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
        features['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)
        
        features['is_weekend'] = 1 if day_of_week >= 5 else 0
        
        # Time Category
        if 6 <= hour < 12:
            time_cat = 0 # Morning
        elif 12 <= hour < 18:
            time_cat = 1 # Afternoon
        elif 18 <= hour < 22:
            time_cat = 2 # Evening
        else:
            time_cat = 3 # Night
        features['time_category'] = time_cat
        
        # --- Advanced Features ---
        # Delta Mean
        if self.prev_mean is not None:
            features['delta_mean'] = features['mean'] - self.prev_mean
        else:
            features['delta_mean'] = 0.0
        self.prev_mean = features['mean']
        
        # Rolling Mean 3
        self.rolling_means.append(features['mean'])
        if len(self.rolling_means) > 3:
            self.rolling_means.pop(0)
        features['rolling_mean_3'] = np.mean(self.rolling_means)
        
        # Zero Crossing Rate (after centering)
        centered = current_data - features['mean']
        zero_crossings = np.where(np.diff(np.sign(centered)))[0]
        features['zero_crossing_rate'] = len(zero_crossings) / len(current_data)
        
        # Peak Count (Local Maxima)
        # Simple heuristic: value > mean + std
        threshold = features['mean'] + features['std']
        peaks = np.where(current_data > threshold)[0]
        # Filter close peaks? For simplicity, just usage count above threshold
        features['peak_count'] = len(peaks)
        
        return features

    def process_all_windows(self, window_generator):
        """Processes a generator of windows and returns a feature DataFrame."""
        # Reset state
        self.prev_mean = None
        self.rolling_means = []
        
        feature_list = []
        for window in window_generator:
            feature_list.append(self.extract_features(window))
            
        return pd.DataFrame(feature_list)

if __name__ == "__main__":
    from preprocessing import DataPreprocessor
    
    dp = DataPreprocessor()
    df = dp.load_data("data/raw/household_power_consumption.csv")
    
    if df is not None:
        # Just process a small chunk for testing
        df_subset = df.iloc[:3600].copy() # 1 hour
        window_gen = dp.create_sliding_windows(df_subset, window_size_seconds=60)
        
        fe = FeatureEngineer()
        print("Extracting features...")
        features_df = fe.process_all_windows(window_gen)
        
        print("Feature DataFrame Shape:", features_df.shape)
        print("Columns:", features_df.columns.tolist())
        print(features_df.head())
