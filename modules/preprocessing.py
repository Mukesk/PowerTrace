import pandas as pd
import numpy as np
import yaml

class DataPreprocessor:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
    def load_data(self, path):
        """Loads CSV data and parses timestamps."""
        try:
            df = pd.read_csv(path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp').reset_index(drop=True)
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

    def validate_data(self, df):
        """Checks for missing values, outliers, and continuity."""
        report = {
            "missing_values": df.isnull().sum().to_dict(),
            "duplicates": df.duplicated().sum(),
            "continuity_gaps": []
        }
        
        # Check continuity (assuming 1s sampling rate)
        time_diff = df['timestamp'].diff().dt.total_seconds()
        gaps = time_diff[time_diff > 1.5] # Allow small jitter
        if not gaps.empty:
            report["continuity_gaps"] = len(gaps)
            # Fill gaps if needed, for now just report
            # Simple forward fill for small gaps could be implemented here
            
        # Basic outlier check (just for reporting, not removal necessarily)
        # Z-score > 3
        mean = df['current_A'].mean()
        std = df['current_A'].std()
        outliers = df[np.abs(df['current_A'] - mean) > 3 * std]
        report["potential_outliers"] = len(outliers)
        
        return df, report

    def create_sliding_windows(self, df, window_size_seconds=60):
        """Creates sliding windows from the dataframe."""
        # This can be memory intensive for large datasets.
        # For efficient processing, we'll use a generator or stride tricks if needed.
        # But for 1 week of second-level data (~600k rows), it fits in memory.
        
        # Instead of duplicating data, we might just return indices or
        # aggregate features directly. However, the requirement implies
        # creating window objects for feature extraction.
        
        # Let's return a list of windows (DataFrames) or a 3D numpy array.
        # A 3D array [n_windows, window_size, n_features] is efficient for DL,
        # but for statistical features, we often iterate.
        
        # Generator approach to save memory
        values = df['current_A'].values
        timestamps = df['timestamp'].values
        
        # Step size = 1 second (sliding by 1)
        # This creates massive overlap.
        # Usually for anomaly detection we might slide by 1, but for training efficiency
        # maybe we slide by window_size//2 or window_size.
        # The prompt asks for "Second-level current data" and "Real-time detection".
        # Real-time implies we process every new second (slide=1).
        
        num_windows = len(df) - window_size_seconds + 1
        
        # Just return the raw data and let feature extractor handle windowing
        # to avoid massive memory usage here if we were to materialize all windows.
        # But to strictly follow "Create sliding windows", I'll provide a generator.
        
        for i in range(0, num_windows, 1): # Slide by 1 for maximum resolution
             yield df.iloc[i : i + window_size_seconds].copy()

if __name__ == "__main__":
    dp = DataPreprocessor()
    df = dp.load_data("data/raw/household_power_consumption.csv")
    if df is not None:
        df, report = dp.validate_data(df)
        print("Data validation report:", report)
        
        print("Testing window generation (first 5)...")
        window_gen = dp.create_sliding_windows(df, window_size_seconds=30)
        for i, window in enumerate(window_gen):
            if i >=5: break
            print(f"Window {i}: {window['timestamp'].iloc[0]} - {window['timestamp'].iloc[-1]}, Mean Current: {window['current_A'].mean():.2f}")
