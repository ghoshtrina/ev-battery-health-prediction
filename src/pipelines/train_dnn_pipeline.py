"""
Complete pipeline for training the Deep Neural Network model.

This pipeline:
1. Generates synthetic data
2. Cleans the data
3. Validates data schema
4. Splits into train/val/test
5. Trains DNN model with feature scaling
6. Evaluates on test set
7. Saves model artifacts
"""

from src.utils.seed import set_seed
from src.data.make_synthetic import make_dataset
from src.data.clean import clean
from src.data.check import run_checks
from src.data.split import split_train_val_test
from src.models.train_dnn import train_model
from src.models.evaluate import evaluate_model

import torch
import joblib
import os
import pandas as pd


def main():
    set_seed(42)

    # File locations
    raw_path = "data/raw/ev_battery_health.csv"
    clean_path = "data/interim/clean.csv"
    out_dir = "data/processed"

    print("=" * 60)
    print("  DNN Training Pipeline for EV Battery Health Prediction")
    print("=" * 60)

    print("\n1) Generating synthetic data...")
    make_dataset(out_path=raw_path)

    print("\n2) Cleaning data...")
    clean(in_path=raw_path, out_path=clean_path)

    print("\n3) Running data checks...")
    run_checks(in_path=clean_path)

    print("\n4) Splitting data (train/val/test)...")
    paths = split_train_val_test(in_path=clean_path, out_dir=out_dir)
    print(f"   Train: {paths['train']}")
    print(f"   Val:   {paths['val']}")
    print(f"   Test:  {paths['test']}")

    print("\n5) Training Deep Neural Network...")
    print("   (This may take a few minutes)")
    model, scaler, run_id = train_model(paths, params_path="configs/params.yaml")
    print(f"   -> MLflow run_id: {run_id}")

    # Save model and scaler with joblib/torch
    print("\n6) Saving model artifacts...")
    os.makedirs("artifacts", exist_ok=True)

    # Save PyTorch model state dict
    torch.save(model.state_dict(), "artifacts/dnn_model.pth")
    print("   -> Saved: artifacts/dnn_model.pth")

    # Save scaler
    joblib.dump(scaler, "artifacts/dnn_scaler.joblib")
    print("   -> Saved: artifacts/dnn_scaler.joblib")

    # Save feature names
    train_df = pd.read_csv(paths["train"])
    feature_names = train_df.drop(columns=["state_of_health"]).columns.tolist()
    with open("artifacts/feature_names.txt", "w") as f:
        f.write("\n".join(feature_names))
    print("   -> Saved: artifacts/feature_names.txt")

    print("\n7) Evaluating on TEST set...")
    # Create a wrapper that implements predict() method for evaluate_model
    class DNNWrapper:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler

        def predict(self, X):
            from src.models.train_dnn import predict
            return predict(self.model, self.scaler, X)

    dnn_wrapper = DNNWrapper(model, scaler)
    evaluate_model(dnn_wrapper, paths, run_id=run_id)

    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)
    print("\nTo view results in MLflow UI:")
    print("  mlflow ui --backend-store-uri ./mlruns --port 5000")
    print("  Then open: http://localhost:5000")
    print("\nModel artifacts saved in ./artifacts/")


if __name__ == "__main__":
    main()
