import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta

class DataGenerator:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
        
        self.sampling_rate = self.config["data"]["sampling_rate"]
        # Default start time
        self.start_time = datetime(2023, 1, 1, 0, 0, 0)
    
    def generate_normal_data(self, days=7):
        """Generates normal household electricity consumption data."""
        # Calculate total seconds
        total_seconds = days * 24 * 3600
        timestamps = [self.start_time + timedelta(seconds=i) for i in range(total_seconds)]
        
        # Base load (fridge, standby devices)
        base_load = np.random.normal(0.5, 0.05, total_seconds)
        
        # Daily patterns (morning, evening peaks)
        # 24-hour cycle
        time_points = np.linspace(0, days * 24, total_seconds)
        daily_pattern = (
            1.5 * np.exp(-((time_points % 24 - 8) ** 2) / 2) +  # Morning peak ~8am
            2.0 * np.exp(-((time_points % 24 - 19) ** 2) / 4)   # Evening peak ~7pm
        )
        # Add some random noise to peak times and magnitudes
        daily_pattern += np.random.normal(0, 0.1, total_seconds)
        
        # Random appliance usage (short spikes)
        # Probability of appliance turning on
        appliance_prob = 0.005 # Once every ~200 seconds
        appliance_spikes = np.random.choice([0, 1], size=total_seconds, p=[1-appliance_prob, appliance_prob]) * np.random.uniform(2, 10, total_seconds)
        
        # Smoothing spikes to look more like real appliance usage (lasts a few seconds)
        # Simple convolution to stretch spikes
        kernel = np.ones(60) # 1 minute duration on average
        appliance_load = np.convolve(appliance_spikes, kernel, mode='same')
        
        # Weekend effect: specialized pattern could be added here, 
        # but for now we assume similar structure with just random variation
        
        current_readings = base_load + daily_pattern + appliance_load
        
        # Ensure non-negative
        current_readings = np.maximum(current_readings, 0)
        
        df = pd.DataFrame({
            'timestamp': timestamps,
            'current_A': current_readings
        })
        
        return df

    def inject_anomalies(self, df):
        """Injects synthetic anomalies based on config."""
        df_anom = df.copy()
        df_anom['label'] = 0 # 0 for normal, 1 for anomaly
        
        # We'll just append anomaly periods to the end or modify existing?
        # The prompt implies we need specific test cases.
        # Let's create a separate test set with anomalies injected.
        
        anomalies = self.config["evaluation"]["synthetic_anomalies"]
        
        # Helper to inject logic
        # For simplicity, we will generate a FRESH day for each anomaly type to test detection
        # Or we can inject into the last day of the normal data if we want a continuous stream.
        # Let's generate a new DataFrame for anomalies to avoid messing up training data
        
        test_duration_days = 1
        test_seconds = test_duration_days * 24 * 3600
        start_test = df['timestamp'].iloc[-1] + timedelta(seconds=1)
        test_timestamps = [start_test + timedelta(seconds=i) for i in range(test_seconds)]
        
        # Base normal generation for background
        # Reuse logic briefly (could refactor, but keeping it simple)
        time_points = np.linspace(0, 24, test_seconds)
        base = np.random.normal(0.5, 0.05, test_seconds) + \
               1.5 * np.exp(-((time_points - 8) ** 2) / 2) + \
               2.0 * np.exp(-((time_points - 19) ** 2) / 4)
        base = np.maximum(base, 0)
        
        test_df = pd.DataFrame({'timestamp': test_timestamps, 'current_A': base, 'label': 0})
        
        # Inject anomalies at specific times
        # 1. Persistent high load (2x normal)
        # Let's apply this to a 2-hour window
        idx_high = (test_df['timestamp'].dt.hour >= 10) & (test_df['timestamp'].dt.hour < 12)
        test_df.loc[idx_high, 'current_A'] *= 2.0
        test_df.loc[idx_high, 'label'] = 1
        
        # 2. Night spike (+5A during 12am-6am)
        # This might overlap with start of day, let's put it next 'night' or just early morning
        idx_night = (test_df['timestamp'].dt.hour >= 2) & (test_df['timestamp'].dt.hour < 4)
        test_df.loc[idx_night, 'current_A'] += 5.0
        test_df.loc[idx_night, 'label'] = 1
        
        # 3. Continuous leakage (+0.5A baseline)
        idx_leak = (test_df['timestamp'].dt.hour >= 14) & (test_df['timestamp'].dt.hour < 16)
        test_df.loc[idx_leak, 'current_A'] += 0.5
        test_df.loc[idx_leak, 'label'] = 1
        
        # 4. Sudden spike then normal (short burst)
        # At 18:00
        spike_time = start_test.replace(hour=18, minute=0, second=0)
        try:
             idx_spike = test_df[test_df['timestamp'] == spike_time].index[0]
             # Spike duration 5s
             test_df.loc[idx_spike:idx_spike+5, 'current_A'] += 10.0
             test_df.loc[idx_spike:idx_spike+5, 'label'] = 1
        except IndexError:
            pass

        # 5. Gradual increase
        # 20:00 to 21:00
        idx_grad = (test_df['timestamp'].dt.hour >= 20) & (test_df['timestamp'].dt.hour < 21)
        # Linear increase
        n_points = idx_grad.sum()
        increase = np.linspace(0, 5.0, n_points)
        test_df.loc[idx_grad, 'current_A'] += increase
        test_df.loc[idx_grad, 'label'] = 1
        
        return test_df

if __name__ == "__main__":
    import os
    dg = DataGenerator()
    print("Generating normal data...")
    normal_df = dg.generate_normal_data(days=7)
    
    # Save training data
    os.makedirs("data/raw", exist_ok=True)
    normal_df.to_csv("data/raw/household_power_consumption.csv", index=False)
    print(f"Saved {len(normal_df)} rows to data/raw/household_power_consumption.csv")
    
    print("Generating synthetic test data with anomalies...")
    anom_df = dg.inject_anomalies(normal_df)
    anom_df.to_csv("data/raw/synthetic_data.csv", index=False)
    print(f"Saved {len(anom_df)} rows to data/raw/synthetic_data.csv")
