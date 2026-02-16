# Household Electricity Anomaly Detection System

A production-ready unsupervised anomaly detection system for household electricity monitoring, designed for deployment on edge devices (Raspberry Pi/ESP32).

## Features

- **Data Preprocessing**: Validates quality and creates sliding windows (30s, 60s, 120s).
- **Feature Engineering**: Extracts statistical, temporal, and advanced features (cyclical encoding).
- **Model Training**: Implements Isolation Forest, Local Outlier Factor, and One-Class SVM.
- **Threshold Optimization**: Uses percentile, statistical, and visual methods.
- **Evaluation**: Tests against synthetic anomalies (Persistent high load, Night spike, Leakage, etc.).
- **Real-time Inference**: Optimized for <100ms latency on edge devices.
- **Dashboard**: Visualizes raw data, anomalies, feature importance, and scores.

## Project Structure

```
anomaly_detection_system/
├── config/             # Configuration files
├── data/               # Raw and processed data
├── models/             # Saved models and checkpoints
├── modules/            # Core logic (preprocessing, features, training, etc.)
├── deployment/         # Edge deployment scripts
├── notebooks/          # Demo notebooks
├── main.py             # CLI entry point
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository_url>
    cd anomaly_detection_system
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Generate Synthetic Data** (if no real data available):
    ```bash
    python main.py --action generate_data
    ```

2.  **Train Models**:
    ```bash
    python main.py --action train
    ```

3.  **Evaluate Models**:
    ```bash
    python main.py --action evaluate
    ```

4.  **Run Inference**:
    ```bash
    python main.py --action inference --input data/new_data.csv
    ```

## Configuration

All parameters are defined in `config/config.yaml`. You can adjust window sizes, model hyperparameters, and anomaly thresholds there.

## License

MIT
