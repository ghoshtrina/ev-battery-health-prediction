"""
Compare Random Forest and DNN models on the test set.

This script loads both trained models and generates a comprehensive
comparison report including metrics, visualizations, and analysis.
"""

import pandas as pd
import numpy as np
import joblib
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.models.train_dnn import BatteryHealthDNN, predict as dnn_predict
from src.models.postprocess import bucket_soh


def load_models():
    """Load both Random Forest and DNN models."""
    print("Loading models...")

    # Load Random Forest
    try:
        rf_model = joblib.load("artifacts/random_forest.joblib")
        print("  ✓ Random Forest loaded")
    except FileNotFoundError:
        print("  ✗ Random Forest model not found. Train it first with:")
        print("    python -m src.pipelines.train_pipeline")
        rf_model = None

    # Load DNN
    try:
        dnn_model = BatteryHealthDNN()
        dnn_model.load_state_dict(torch.load("artifacts/dnn_model.pth"))
        dnn_model.eval()
        dnn_scaler = joblib.load("artifacts/dnn_scaler.joblib")
        print("  ✓ DNN loaded")
    except FileNotFoundError:
        print("  ✗ DNN model not found. Train it first with:")
        print("    python -m src.pipelines.train_dnn_pipeline")
        dnn_model = None
        dnn_scaler = None

    return rf_model, (dnn_model, dnn_scaler)


def evaluate_model(model, X, y, model_name, is_dnn=False, scaler=None):
    """Evaluate a model and return metrics."""
    if model is None:
        return None

    if is_dnn:
        predictions = dnn_predict(model, scaler, X)
    else:
        predictions = model.predict(X)

    metrics = {
        "model": model_name,
        "rmse": np.sqrt(mean_squared_error(y, predictions)),
        "mae": mean_absolute_error(y, predictions),
        "r2": r2_score(y, predictions),
        "predictions": predictions,
    }

    return metrics


def print_comparison_table(rf_metrics, dnn_metrics):
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print("  MODEL PERFORMANCE COMPARISON")
    print("=" * 70)

    if rf_metrics and dnn_metrics:
        print(f"\n{'Metric':<15} {'Random Forest':<20} {'DNN':<20} {'Winner':<15}")
        print("-" * 70)

        # RMSE
        rf_rmse = rf_metrics['rmse']
        dnn_rmse = dnn_metrics['rmse']
        winner = "DNN 🏆" if dnn_rmse < rf_rmse else "Random Forest 🏆"
        print(f"{'RMSE':<15} {rf_rmse:<20.4f} {dnn_rmse:<20.4f} {winner:<15}")

        # MAE
        rf_mae = rf_metrics['mae']
        dnn_mae = dnn_metrics['mae']
        winner = "DNN 🏆" if dnn_mae < rf_mae else "Random Forest 🏆"
        print(f"{'MAE':<15} {rf_mae:<20.4f} {dnn_mae:<20.4f} {winner:<15}")

        # R²
        rf_r2 = rf_metrics['r2']
        dnn_r2 = dnn_metrics['r2']
        winner = "DNN 🏆" if dnn_r2 > rf_r2 else "Random Forest 🏆"
        print(f"{'R² Score':<15} {rf_r2:<20.4f} {dnn_r2:<20.4f} {winner:<15}")

        print("-" * 70)

        # Overall winner
        dnn_wins = sum([
            dnn_rmse < rf_rmse,
            dnn_mae < rf_mae,
            dnn_r2 > rf_r2
        ])

        if dnn_wins >= 2:
            print("\n🏆 OVERALL WINNER: DNN (Deep Neural Network)")
        else:
            print("\n🏆 OVERALL WINNER: Random Forest")

        print("=" * 70)

    elif rf_metrics:
        print("\nRandom Forest Results:")
        print(f"  RMSE: {rf_metrics['rmse']:.4f}")
        print(f"  MAE:  {rf_metrics['mae']:.4f}")
        print(f"  R²:   {rf_metrics['r2']:.4f}")

    elif dnn_metrics:
        print("\nDNN Results:")
        print(f"  RMSE: {dnn_metrics['rmse']:.4f}")
        print(f"  MAE:  {dnn_metrics['mae']:.4f}")
        print(f"  R²:   {dnn_metrics['r2']:.4f}")


def plot_predictions(y_true, rf_pred, dnn_pred, save_path="artifacts/model_comparison.png"):
    """Create comparison visualizations."""
    if rf_pred is None and dnn_pred is None:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Comparison: Random Forest vs DNN', fontsize=16, fontweight='bold')

    # Plot 1: Actual vs Predicted (Random Forest)
    if rf_pred is not None:
        ax1 = axes[0, 0]
        ax1.scatter(y_true, rf_pred, alpha=0.5, s=20)
        ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        ax1.set_xlabel('Actual SOH')
        ax1.set_ylabel('Predicted SOH')
        ax1.set_title('Random Forest: Actual vs Predicted')
        ax1.grid(True, alpha=0.3)

    # Plot 2: Actual vs Predicted (DNN)
    if dnn_pred is not None:
        ax2 = axes[0, 1]
        ax2.scatter(y_true, dnn_pred, alpha=0.5, s=20, color='green')
        ax2.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        ax2.set_xlabel('Actual SOH')
        ax2.set_ylabel('Predicted SOH')
        ax2.set_title('DNN: Actual vs Predicted')
        ax2.grid(True, alpha=0.3)

    # Plot 3: Error Distribution (Random Forest)
    if rf_pred is not None:
        ax3 = axes[1, 0]
        rf_errors = y_true - rf_pred
        ax3.hist(rf_errors, bins=30, alpha=0.7, edgecolor='black')
        ax3.axvline(0, color='red', linestyle='--', linewidth=2)
        ax3.set_xlabel('Prediction Error (Actual - Predicted)')
        ax3.set_ylabel('Frequency')
        ax3.set_title(f'Random Forest: Error Distribution\n(Mean: {rf_errors.mean():.3f}, Std: {rf_errors.std():.3f})')
        ax3.grid(True, alpha=0.3)

    # Plot 4: Error Distribution (DNN)
    if dnn_pred is not None:
        ax4 = axes[1, 1]
        dnn_errors = y_true - dnn_pred
        ax4.hist(dnn_errors, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax4.axvline(0, color='red', linestyle='--', linewidth=2)
        ax4.set_xlabel('Prediction Error (Actual - Predicted)')
        ax4.set_ylabel('Frequency')
        ax4.set_title(f'DNN: Error Distribution\n(Mean: {dnn_errors.mean():.3f}, Std: {dnn_errors.std():.3f})')
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Comparison plot saved to: {save_path}")


def bucket_accuracy(y_true, y_pred):
    """Calculate bucket classification accuracy."""
    true_buckets = [bucket_soh(soh) for soh in y_true]
    pred_buckets = [bucket_soh(soh) for soh in y_pred]

    correct = sum([t == p for t, p in zip(true_buckets, pred_buckets)])
    accuracy = correct / len(true_buckets)

    return accuracy


def main():
    """Main comparison function."""
    print("=" * 70)
    print("  EV BATTERY HEALTH PREDICTION - MODEL COMPARISON")
    print("=" * 70)

    # Load test data
    print("\nLoading test data...")
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df.drop(columns=["state_of_health"])
    y_test = test_df["state_of_health"].values
    print(f"  ✓ Test set loaded: {len(test_df)} samples")

    # Load models
    rf_model, (dnn_model, dnn_scaler) = load_models()

    # Evaluate Random Forest
    rf_metrics = None
    if rf_model is not None:
        print("\nEvaluating Random Forest...")
        rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")
        print("  ✓ Evaluation complete")

    # Evaluate DNN
    dnn_metrics = None
    if dnn_model is not None:
        print("\nEvaluating DNN...")
        dnn_metrics = evaluate_model(
            dnn_model, X_test, y_test, "DNN",
            is_dnn=True, scaler=dnn_scaler
        )
        print("  ✓ Evaluation complete")

    # Print comparison
    print_comparison_table(rf_metrics, dnn_metrics)

    # Bucket accuracy
    if rf_metrics and dnn_metrics:
        print("\n" + "=" * 70)
        print("  BUCKET CLASSIFICATION ACCURACY")
        print("=" * 70)

        rf_bucket_acc = bucket_accuracy(y_test, rf_metrics['predictions'])
        dnn_bucket_acc = bucket_accuracy(y_test, dnn_metrics['predictions'])

        print(f"\nRandom Forest: {rf_bucket_acc*100:.2f}%")
        print(f"DNN:           {dnn_bucket_acc*100:.2f}%")

        winner = "DNN 🏆" if dnn_bucket_acc > rf_bucket_acc else "Random Forest 🏆"
        print(f"\nWinner: {winner}")
        print("=" * 70)

    # Create visualizations
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend

        rf_pred = rf_metrics['predictions'] if rf_metrics else None
        dnn_pred = dnn_metrics['predictions'] if dnn_metrics else None

        if rf_pred is not None or dnn_pred is not None:
            plot_predictions(y_test, rf_pred, dnn_pred)
    except ImportError:
        print("\nℹ️  Install matplotlib to generate comparison plots:")
        print("   pip install matplotlib seaborn")

    # Save detailed results
    if rf_metrics and dnn_metrics:
        results_df = pd.DataFrame({
            'actual_soh': y_test,
            'rf_prediction': rf_metrics['predictions'],
            'dnn_prediction': dnn_metrics['predictions'],
            'rf_error': y_test - rf_metrics['predictions'],
            'dnn_error': y_test - dnn_metrics['predictions'],
        })

        results_path = "artifacts/model_comparison.csv"
        results_df.to_csv(results_path, index=False)
        print(f"\n💾 Detailed results saved to: {results_path}")

    print("\n" + "=" * 70)
    print("  Comparison Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
