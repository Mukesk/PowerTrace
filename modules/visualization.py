import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

class Visualizer:
    def __init__(self, save_dir="reports/figures"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        
    def plot_time_series(self, df, anomalies=None, title="Current Consumption", save_name="time_series.png"):
        """
        Plots the time series of current consumption.
        If anomalies (boolean series/array) is provided, highlights them.
        """
        plt.figure(figsize=(15, 6))
        plt.plot(df['timestamp'], df['current_A'], label='Current (A)', color='blue', alpha=0.7)
        
        if anomalies is not None:
            # anomalies might be window-based (1 value per minute) or point-based.
            # If point-based, plot red dots
            if len(anomalies) == len(df):
                anom_indices = df[anomalies].index
                plt.scatter(df.loc[anom_indices, 'timestamp'], df.loc[anom_indices, 'current_A'], 
                            color='red', label='Anomaly', s=20, zorder=5)
            # If window-based, we might need to map back to time ranges. 
            # For simplicity, assume input aligned with df.
                
        plt.title(title)
        plt.xlabel("Time")
        plt.ylabel("Current (A)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name))
        plt.close()

    def plot_anomaly_scores(self, scores, threshold=None, save_name="score_dist.png"):
        plt.figure(figsize=(10, 6))
        sns.histplot(scores, kde=True, bins=50)
        if threshold is not None:
            plt.axvline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.3f}')
        plt.title("Anomaly Score Distribution")
        plt.xlabel("Score")
        plt.legend()
        plt.savefig(os.path.join(self.save_dir, save_name))
        plt.close()

    def plot_feature_importance(self, feature_names, importance_scores, save_name="feature_imp.png"):
        """Plots feature importance bar chart."""
        # Sort
        indices = np.argsort(importance_scores)
        
        plt.figure(figsize=(10, 8))
        plt.title("Feature Importance")
        plt.barh(range(len(indices)), importance_scores[indices], align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel("Relative Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name))
        plt.close()

    def plot_confusion_matrix(self, cm, save_name="confusion_matrix.png"):
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name))
        plt.close()

    def plot_correlation_heatmap(self, df_features, save_name="correlation.png"):
        plt.figure(figsize=(12, 10))
        corr = df_features.corr()
        sns.heatmap(corr, cmap='coolwarm', center=0, annot=False)
        plt.title("Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name))
        plt.close()

if __name__ == "__main__":
    # Test
    viz = Visualizer()
    
    # Dummy data
    dates = pd.date_range("2023-01-01", periods=1000, freq="1min")
    vals = np.random.normal(0, 1, 1000)
    anoms = vals > 2
    df = pd.DataFrame({'timestamp': dates, 'current_A': vals})
    
    viz.plot_time_series(df, anomalies=anoms)
    # viz.plot_anomaly_scores(np.random.normal(0, 1, 1000), threshold=-2)
    print("Plots saved to reports/figures")
