import argparse
import sys
import os
import yaml

# Ensure project root is in path
sys.path.append(os.getcwd())

from modules.data_generator import DataGenerator
from modules.preprocessing import DataPreprocessor
from modules.train import ModelTrainer
from modules.evaluation import ModelEvaluator
from modules.inference import AnomalyDetector

def main():
    parser = argparse.ArgumentParser(description="Household Electricity Anomaly Detection System")
    parser.add_argument("--action", type=str, required=True, 
                        choices=["generate_data", "train", "evaluate", "inference", "tune"],
                        help="Action to perform")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Check config
    if not os.path.exists(args.config):
        print(f"Config file not found: {args.config}")
        sys.exit(1)
        
    print(f"Action: {args.action}")
    
    if args.action == "generate_data":
        dg = DataGenerator(args.config)
        print("Generating normal data...")
        df = dg.generate_normal_data(days=7)
        output_path = "data/raw/household_power_consumption.csv"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Data saved to {output_path}")
        
    elif args.action == "train":
        trainer = ModelTrainer(args.config)
        trainer.run_training_pipeline()
        
    elif args.action == "evaluate":
        evaluator = ModelEvaluator(args.config)
        evaluator.evaluate()
        
    elif args.action == "inference":
        # Run inference on synthetic test data for demo
        detector = AnomalyDetector(args.config)
        
        # Generate some data on the fly or load
        print("Running inference on generated data...")
        dg = DataGenerator(args.config)
        # 2 hours of data with anomalies
        data = dg.inject_anomalies(dg.generate_normal_data(days=1)).iloc[:7200]
        
        # Process in hourly batches
        res, score, details = detector.detect_hourly(data)
        print(f"Result: {res}")
        print(f"Score: {score}")
        print(f"Details: {details}")
        
    elif args.action == "tune":
        # Lazy import
        from modules.tuning import HyperparameterTuner
        tuner = HyperparameterTuner(args.config)
        tuner.run_grid_search()

if __name__ == "__main__":
    main()
