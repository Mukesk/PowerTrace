import logging
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s — %(message)s')
logger = logging.getLogger(__name__)
import pandas as pd
import numpy as np
import joblib
import yaml
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from modules.features import FeatureEngineer
from modules.thresholding import ThresholdOptimizer

class EdgeInference:
    def __init__(self, config_path=None):
        if config_path is None:
            # Default to ../config/config.yaml relative to this script
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(script_dir, ".."))
            config_path = os.path.join(project_root, "config", "config.yaml")
            
        self.config_path = config_path
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        # Resolve paths relative to project root
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(self.config_path)))
        self.model_path = os.path.join(project_root, self.config['training']['model_save_path'])
        self.scaler_path = os.path.join(project_root, self.config['training']['scaler_save_path'])
        
        self.model = joblib.load(os.path.join(self.model_path, "isolation_forest.joblib"))
        self.scaler = joblib.load(self.scaler_path)
        
        self.fe = FeatureEngineer(config_path)
        self.to = ThresholdOptimizer(config_path)
        
        self.buffer = []
        self.window_size = self.config['preprocessing']['window_sizes'][1]

    def read_sensor(self):
        """Simulates reading from a sensor."""
        # Returns (timestamp, current_A)
        # In real life, read from ADC/GPIO
        return pd.Timestamp.now(), max(0, np.random.normal(0.5, 0.1))

    def run(self):
        logger.info("Starting Edge Inference Engine...")
        logger.info("Press Ctrl+C to stop.")
        
        try:
            while True:
                timestamp, current = self.read_sensor()
                self.buffer.append({'timestamp': timestamp, 'current_A': current})
                
                # Maintain buffer size
                if len(self.buffer) > self.window_size:
                    self.buffer.pop(0)
                    
                # Process every window_size seconds? Or every second?
                # Real-time usually means every second we check the LAST window.
                if len(self.buffer) == self.window_size:
                    df_win = pd.DataFrame(self.buffer)
                    
                    # Feature Extract
                    feats = self.fe.extract_features(df_win)
                    
                    # Scale
                    feat_vector = pd.DataFrame([feats]) # Single row
                    # Handle NaNs
                    feat_vector = feat_vector.fillna(0)
                    X_scaled = self.scaler.transform(feat_vector)
                    
                    # Predict
                    score = self.model.decision_function(X_scaled)[0]
                    # Threshold (optimized)
                    threshold = self.config.get('anomaly_score_threshold', 0.08)
                    
                    is_anomaly = score < threshold
                    
                    if is_anomaly:
                        logger.warning(f"ANOMALY DETECTED! Score: {score:.3f} Time: {timestamp}")
                        # Log to file or send alert
                        with open("anomalies.log", "a") as log:
                            log.write(f"{timestamp},{score},{current}\n")
                    else:
                        # Print heartbeat every 10s
                        if int(timestamp.timestamp()) % 10 == 0:
                            logger.info(f"Normal. Score: {score:.3f}")
                
                time.sleep(1) # Simulate 1s sample rate
                
                
        except KeyboardInterrupt:
            logger.info("Stopping...")

if __name__ == "__main__":
    edge = EdgeInference()
    edge.run()
