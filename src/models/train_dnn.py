"""
Deep Neural Network (DNN) training for battery State of Health prediction.

Uses PyTorch to build a feedforward neural network with:
- Input layer (6 features)
- Hidden layers with ReLU activation and Dropout
- Output layer (1 continuous value: SOH)
- Feature scaling with StandardScaler
- Early stopping to prevent overfitting
- MLflow experiment tracking
"""

import yaml
import mlflow
import mlflow.pytorch
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os


def regression_metrics(y_true, y_pred):
    """Calculate regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return {
        "rmse": rmse,
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


class BatteryHealthDNN(nn.Module):
    """
    Deep Neural Network for battery State of Health prediction.

    Architecture:
        Input (6) -> Dense(128) -> ReLU -> Dropout(0.2)
                  -> Dense(64)  -> ReLU -> Dropout(0.2)
                  -> Dense(32)  -> ReLU
                  -> Dense(1)   -> Output (SOH)
    """

    def __init__(self, input_dim=6, hidden_dims=[128, 64, 32], dropout_rate=0.2):
        super(BatteryHealthDNN, self).__init__()

        layers = []
        prev_dim = input_dim

        # Build hidden layers
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            # Add dropout after first two hidden layers
            if i < 2:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        # Output layer (no activation for regression)
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience=10, min_delta=0.0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"   EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def train_model(paths: dict, params_path: str = "configs/params.yaml"):
    """
    Trains a Deep Neural Network on train.csv, evaluates on val.csv,
    logs everything to MLflow, and returns (model, scaler, mlflow_run_id).

    Args:
        paths: dict with keys 'train', 'val', 'test' pointing to CSV files
        params_path: path to params.yaml configuration file

    Returns:
        tuple: (model, scaler, run_id)
    """
    # --- Load data ---
    train_df = pd.read_csv(paths["train"])
    val_df = pd.read_csv(paths["val"])

    X_train = train_df.drop(columns=["state_of_health"]).values
    y_train = train_df["state_of_health"].values
    X_val = val_df.drop(columns=["state_of_health"]).values
    y_val = val_df["state_of_health"].values

    feature_names = train_df.drop(columns=["state_of_health"]).columns.tolist()

    # --- Load params ---
    params = yaml.safe_load(open(params_path))
    dnn_cfg = params.get("dnn", {})

    # Hyperparameters with defaults
    hidden_dims = dnn_cfg.get("hidden_dims", [128, 64, 32])
    dropout_rate = dnn_cfg.get("dropout_rate", 0.2)
    learning_rate = dnn_cfg.get("learning_rate", 0.001)
    batch_size = dnn_cfg.get("batch_size", 32)
    epochs = dnn_cfg.get("epochs", 200)
    early_stop_patience = dnn_cfg.get("early_stop_patience", 15)
    seed = params.get("random_seed", 42)

    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- Feature scaling (CRITICAL for neural networks!) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # --- Convert to PyTorch tensors ---
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_val_tensor = torch.FloatTensor(X_val_scaled)
    y_val_tensor = torch.FloatTensor(y_val).reshape(-1, 1)

    # --- Create DataLoaders ---
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # --- Initialize model ---
    input_dim = X_train.shape[1]
    model = BatteryHealthDNN(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout_rate=dropout_rate
    )

    # --- Loss and optimizer ---
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # --- Early stopping ---
    early_stopping = EarlyStopping(patience=early_stop_patience, min_delta=0.001, verbose=True)

    # --- MLflow logging ---
    mlflow.set_experiment("ev-battery-soh")
    with mlflow.start_run() as run:
        # Log hyperparameters
        mlflow.log_params({
            "model": "DNN",
            "hidden_dims": str(hidden_dims),
            "dropout_rate": dropout_rate,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "early_stop_patience": early_stop_patience,
            "random_seed": seed,
            "optimizer": "Adam",
            "loss": "MSE",
        })

        # --- Training loop ---
        print(f"\nTraining DNN for up to {epochs} epochs...")
        best_val_loss = float('inf')
        best_model_state = None

        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * batch_X.size(0)

            train_loss /= len(train_loader.dataset)

            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_X.size(0)

            val_loss /= len(val_loader.dataset)

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()

            # Print progress every 10 epochs
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            # Log to MLflow every 10 epochs
            if (epoch + 1) % 10 == 0:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }, step=epoch+1)

            # Early stopping check
            early_stopping(val_loss)
            if early_stopping.early_stop:
                print(f"   Early stopping triggered at epoch {epoch+1}")
                break

        # --- Load best model ---
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # --- Final evaluation ---
        model.eval()
        with torch.no_grad():
            y_pred_train = model(X_train_tensor).numpy().flatten()
            y_pred_val = model(X_val_tensor).numpy().flatten()

        # Calculate metrics
        train_metrics = regression_metrics(y_train, y_pred_train)
        val_metrics = regression_metrics(y_val, y_pred_val)

        # Log final metrics
        mlflow.log_metrics({
            "train_rmse": train_metrics["rmse"],
            "train_mae": train_metrics["mae"],
            "train_r2": train_metrics["r2"],
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_r2": val_metrics["r2"],
        })

        # Log feature names
        mlflow.log_text("\n".join(feature_names), "feature_names.txt")

        # Save model to MLflow
        mlflow.pytorch.log_model(model, artifact_path="model")

        # Also log the scaler (needed for inference!)
        mlflow.log_dict({
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist(),
        }, "scaler_params.json")

        run_id = run.info.run_id

    # --- Print results ---
    print(f"\n[Train] RMSE={train_metrics['rmse']:.3f}  MAE={train_metrics['mae']:.3f}  R2={train_metrics['r2']:.3f}")
    print(f"[ Val ] RMSE={val_metrics['rmse']:.3f}  MAE={val_metrics['mae']:.3f}  R2={val_metrics['r2']:.3f}")

    return model, scaler, run_id


def load_model_for_inference(model_path, scaler_path):
    """
    Load a trained DNN model and scaler for inference.

    Args:
        model_path: path to saved PyTorch model (.pth file)
        scaler_path: path to saved StandardScaler (.joblib file)

    Returns:
        tuple: (model, scaler)
    """
    model = BatteryHealthDNN()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    scaler = joblib.load(scaler_path)

    return model, scaler


def predict(model, scaler, X):
    """
    Make predictions with a trained DNN model.

    Args:
        model: trained BatteryHealthDNN model
        scaler: fitted StandardScaler
        X: input features (numpy array or pandas DataFrame)

    Returns:
        numpy array of predictions
    """
    # Convert to numpy if needed
    if hasattr(X, 'values'):
        X = X.values

    # Scale features
    X_scaled = scaler.transform(X)

    # Convert to tensor
    X_tensor = torch.FloatTensor(X_scaled)

    # Predict
    model.eval()
    with torch.no_grad():
        predictions = model(X_tensor).numpy().flatten()

    return predictions
