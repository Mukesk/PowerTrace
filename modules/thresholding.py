import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

class ThresholdOptimizer:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
    def calculate_scores(self, model, X_scaled):
        """Calculates anomaly scores (lower is more anomalous for IsoForest)."""
        # IsoForest: decision_function returns negative values for anomalies, positive for inliers
        # However, score_samples is the opposite usually? 
        # For IsoForest decision_function: The anomaly score of the input samples. 
        # The lower, the more abnormal. 
        # We generally want a score where HIGHER is more anomalous for easier thresholding,
        # but let's stick to the model's native output and adjust thresholding logic.
        
        # In sklearn IsolationForest:
        # decision_function(X) = average_path_length - c(n)
        # negative scores represent outliers, positive represent inliers.
        
        scores = model.decision_function(X_scaled)
        return scores

    def get_percentile_threshold(self, scores, percentile=1):
        """Returns the threshold at the given percentile."""
        # Since lower scores are more anomalous, we look effectively at the bottom X%
        return np.percentile(scores, percentile)

    def get_statistical_threshold(self, scores, n_std=3):
        """Returns mean - n_std * std."""
        # Assuming normal distribution of scores (often not true for anomalies, but okay for main cluster)
        return np.mean(scores) - n_std * np.std(scores)

    def plot_score_distribution(self, scores, threshold=None, save_path=None):
        """Plots histogram of anomaly scores."""
        plt.figure(figsize=(10, 6))
        sns.histplot(scores, bins=50, kde=True)
        if threshold is not None:
            plt.axvline(threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.3f}')
        plt.title("Anomaly Score Distribution")
        plt.xlabel("Score (Lower is more anomalous)")
        plt.ylabel("Frequency")
        plt.legend()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            return plt.gcf()

    def optimize_aggregation_threshold(self, anomaly_flags, window_timestamps, target_fp_rate=0.05):
        """
        Finds optimal N (aggregation threshold) to minimize false positives on normal data.
        anomaly_flags: boolean array where True is anomalous window
        window_timestamps: corresponding timestamps
        """
        # We assume the input data is "clean" validation data
        # We want to find N such that we don't flag an "Hourly Anomaly" too often.
        
        df_temp = pd.DataFrame({'timestamp': window_timestamps, 'is_anomaly': anomaly_flags})
        df_temp.set_index('timestamp', inplace=True)
        
        # Resample to hourly and count anomalies
        hourly_counts = df_temp.resample('1H').sum()['is_anomaly']
        
        # Check different N values
        possible_Ns = list(range(1, 20))
        best_N = 1
        lowest_fp = 1.0
        
        for N in possible_Ns:
            # Count how many hours have >= N anomalies
            false_positives = (hourly_counts >= N).sum()
            fp_rate = false_positives / len(hourly_counts)
            
            if fp_rate <= target_fp_rate:
                best_N = N
                lowest_fp = fp_rate
                break # Found the smallest N that satisfies the condition
                
        return best_N, lowest_fp

    def apply_threshold(self, scores, threshold, aggregation_n=None, timestamps=None):
        """
        Applies threshold and optionally aggregation.
        Returns:
            raw_anomalies: boolean array (True if score < threshold)
            aggregated_anomalies: boolean array (if aggregation logic used)
        """
        raw_anomalies = scores < threshold
        
        if aggregation_n is not None and timestamps is not None:
            # This requires sliding window aggregation on the boolean flags
            # We need to map back to original windows
            
            # Simple approach: Rolling sum of boolean flags
            s = pd.Series(raw_anomalies, index=timestamps)
            # Rolling window of 1 hour (assuming timestamps are sorted)
            rolling_counts = s.rolling('1H').sum()
            
            aggregated_anomalies = rolling_counts >= aggregation_n
            return raw_anomalies, aggregated_anomalies.values
        
        return raw_anomalies, None
