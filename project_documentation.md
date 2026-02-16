# Household Electricity Anomaly Detection System - Technical Documentation

## 1. Executive Summary
This project implements a production-ready unsupervised anomaly detection system for household electricity monitoring. It uses high-frequency current data (1-second resolution) to detect electrical faults, leakage, and abnormal consumption patterns. The system is designed for edge deployment (Raspberry Pi), with lightweight inference (<100ms latency) and robust real-time visualization.

## 2. System Architecture

The system is modular, consisting of the following key components:

### 2.1 Data Pipeline
- **Input**: CSV data via `modules/preprocessing.py`.
- **Validation**: Checks for missing values, outliers, and timestamp continuity.
- **Windowing**: Uses a sliding window approach (default 60 seconds) to capture temporal context.

### 2.2 Feature Engineering (`modules/features.py`)
Extracts a 20-dimensional feature vector for each window:
- **Statistical**: Mean, Std Dev, Min, Max, Range, Percentiles (25th, 75th), Coefficient of Variation.
- **Temporal**: Hour of day (Sine/Cosine encoded), Day of week (Sine/Cosine encoded), Weekend flag, Time category (Morning/Night etc.).
- **Advanced**: Delta mean, Rolling mean, Zero crossing rate, Peak count.

### 2.3 Machine Learning Model (`modules/train.py`)
- **Algorithm**: Isolation Forest (sklearn).
- **Configuration**:
  - `n_estimators`: 200
  - `contamination`: 0.1 (Optimized for improved recall)
  - `max_features`: 1.0
- **Scaling**: StandardScaler is used to normalize features before training and inference.
- **Persistence**: Models are serialized using `joblib`.

### 2.4 Anomaly Detection Logic (`modules/inference.py` & `thresholding.py`)
1.  **Scoring**: The Isolation Forest assigns an anomaly score to each 60-second window.
2.  **Thresholding**: A score below **0.08** (optimized) triggers a raw anomaly flag.
3.  **Aggregation**: If **2 or more** windows in an hour are flagged, the system alerts "ANOMALY DETECTED". This reduces false positives from transient noise.

## 3. Project Structure
```
anomaly_detection_system/
├── config/
│   └── config.yaml          # Central configuration for all parameters
├── data/                    # Raw and processed data storage
├── models/                  # Saved .joblib models and scalers
├── modules/
│   ├── data_generator.py    # Generates synthetic training/test data
│   ├── preprocessing.py     # Data cleaning and windowing
│   ├── features.py          # Feature extraction logic
│   ├── train.py             # Model training pipeline
│   ├── evaluation.py        # F1-score optimization and metrics
│   ├── inference.py         # Real-time inference engine
│   ├── visualization.py     # Static plotting utilities
│   └── thresholding.py      # Threshold optimization logic
├── deployment/
│   ├── edge_inference.py    # Headless script for Raspberry Pi
│   ├── live_dashboard.py    # Real-time GUI dashboard
│   └── retrain.py           # Concept drift detection and retraining
├── notebooks/               # Jupyter notebook demos
├── main.py                  # CLI entry point for all actions
└── requirements.txt         # Python dependencies
```

## 4. Usage Guide

### 4.1 Installation
```bash
git clone <repo_url>
cd anomaly_detection_system
pip install -r requirements.txt
```

### 4.2 Data Generation
Generate synthetic data for training and testing:
```bash
python3 main.py --action generate_data
```

### 4.3 Training
Train the Isolation Forest model on the generated data:
```bash
python3 main.py --action train
```

### 4.4 Evaluation
Evaluate the model against synthetic anomalies (spikes, leakage, drift):
```bash
python3 main.py --action evaluate
```

### 4.5 Real-time Dashboard
Launch the live visualization to see anomalies in real-time:
```bash
python3 deployment/live_dashboard.py
```

## 5. Performance Metrics
Based on the latest evaluation run:
- **Detection Rate (Recall)**: ~42%
- **False Positive Rate (FPR)**: ~4.8%
- **Precision**: ~78%

*Note: The system prioritizes low false alarms. Detection rate can be increased by adjusting `aggregation_threshold` in `config.yaml`, but this may increase false positives.*

## 6. Deployment Strategy
1.  **Edge Device**: Copy the `anomaly_detection_system` folder to the Raspberry Pi.
2.  **Dependencies**: Install Python 3.8+ and requirements.
3.  **Service**: Run `deployment/edge_inference.py` as a systemd service for continuous monitoring.
4.  **Monitoring**: Check `anomalies.log` for detected events.
