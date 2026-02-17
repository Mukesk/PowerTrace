import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import style
import pandas as pd
import numpy as np
import yaml
import joblib
import os
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s — %(message)s')
logger = logging.getLogger(__name__)
from collections import deque

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from modules.features import FeatureEngineer

class LiveDashboard:
    def __init__(self, config_path=None):
        if config_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(script_dir, ".."))
            config_path = os.path.join(project_root, "config", "config.yaml")
            
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(self.config_path)))
        self.model_path = os.path.join(project_root, self.config['training']['model_save_path'])
        self.scaler_path = os.path.join(project_root, self.config['training']['scaler_save_path'])
        
        self.model = joblib.load(os.path.join(self.model_path, "isolation_forest.joblib"))
        self.scaler = joblib.load(self.scaler_path)
        self.fe = FeatureEngineer(config_path)
        
        # Buffer for plotting
        self.buffer_size = 200
        self.timestamps = deque(maxlen=self.buffer_size)
        self.currents = deque(maxlen=self.buffer_size)
        self.scores = deque(maxlen=self.buffer_size)
        self.anomalies = deque(maxlen=self.buffer_size)
        
        # Buffer for processing (need window_size)
        self.window_size = self.config['preprocessing']['window_sizes'][1] # 60
        self.proc_buffer = []

        # Setup Plot
        style.use('fivethirtyeight')
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        self.fig.suptitle('Real-time Anomaly Detection Dashboard')
        
    def read_sensor(self):
        # Simulate data with occasional spikes
        t = pd.Timestamp.now()
        
        # Random noise
        val = max(0, np.random.normal(0.5, 0.1))
        
        # Inject Anomaly randomly (5% chance)
        if np.random.random() < 0.05:
            val += np.random.uniform(5, 10) # Spike
            
        return t, val

    def process_data(self):
        t, val = self.read_sensor()
        
        # Update plotting buffers
        self.timestamps.append(t)
        self.currents.append(val)
        
        # Update processing buffer
        self.proc_buffer.append({'timestamp': t, 'current_A': val})
        if len(self.proc_buffer) > self.window_size:
            self.proc_buffer.pop(0)
            
        score = 0.0
        is_anom = False
        
        if len(self.proc_buffer) == self.window_size:
            df_win = pd.DataFrame(self.proc_buffer)
            feats = self.fe.extract_features(df_win)
            
            feat_vector = pd.DataFrame([feats]).fillna(0)
            X_scaled = self.scaler.transform(feat_vector)
            
            score = self.model.decision_function(X_scaled)[0]
            threshold = self.config.get('anomaly_score_threshold', 0.08)
            
            is_anom = score < threshold
            
        self.scores.append(score)
        self.anomalies.append(1 if is_anom else 0)
        
        return t, val, score, is_anom

    def animate(self, i):
        self.process_data()
        
        # Clear axes
        self.ax1.clear()
        self.ax2.clear()
        
        # Plot Current
        self.ax1.plot(list(self.currents), label='Current (A)', color='blue', linewidth=1.5)
        
        # Highlight anomalies on top chart
        anom_indices = [i for i, x in enumerate(self.anomalies) if x == 1]
        if anom_indices:
            anom_vals = [self.currents[i] for i in anom_indices]
            self.ax1.scatter(anom_indices, anom_vals, color='red', s=50, label='Anomaly', zorder=5)
            
        self.ax1.set_ylabel('Current (A)')
        self.ax1.legend(loc='upper left')
        self.ax1.set_title("Live Power Consumption")
        
        # Plot Scores
        threshold_val = self.config.get('anomaly_score_threshold', 0.08)
        self.ax2.plot(list(self.scores), label='Anomaly Score', color='green', linewidth=1.5)
        self.ax2.axhline(y=threshold_val, color='red', linestyle='--', label=f'Threshold ({threshold_val})')
        self.ax2.set_ylabel('Score')
        self.ax2.set_xlabel('Time (Samples)')
        self.ax2.legend(loc='upper left')
        self.ax2.set_title("Anomaly Confidence Score")
        
        # Real-time Alert
        if self.anomalies and self.anomalies[-1] == 1:
            self.fig.text(0.5, 0.95, '⚠️ ANOMALY DETECTED ⚠️', 
                          fontsize=20, color='white', 
                          bbox=dict(facecolor='red', alpha=0.8, boxstyle='round'),
                          ha='center', va='top')
        else:
             # Clear previous text if any? 
             # Fig text is persistent until cleared, but in animation usually we clear axes.
             # self.fig.text is figure-level. We need to manage it.
             # Easier: use ax1 title or text inside ax
             pass
             
        # Alternative: Use ax1 title modification
        if self.anomalies and self.anomalies[-1] == 1:
             self.ax1.set_title("Live Power Consumption - ⚠️ ANOMALY DETECTED ⚠️", color='red', fontweight='bold')
             # Also tint background?
             self.ax1.set_facecolor('#ffdddd')
        else:
             self.ax1.set_title("Live Power Consumption", color='black')
             self.ax1.set_facecolor('white')
        
        plt.tight_layout()

    def run(self):
        logger.info("Starting Live Dashboard...")
        ani = animation.FuncAnimation(self.fig, self.animate, interval=1000)
        plt.show()

if __name__ == "__main__":
    db = LiveDashboard()
    db.run()
