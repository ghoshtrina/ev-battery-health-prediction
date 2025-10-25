# Deep Neural Network (DNN) Model Guide

## Overview

This guide explains the Deep Neural Network implementation for EV battery State of Health (SOH) prediction. The DNN model provides an alternative to the Random Forest model and uses PyTorch for deep learning.

## Model Architecture

### Network Structure

```
Input Layer (6 features)
    ↓
Dense Layer (128 units) + ReLU + Dropout(0.2)
    ↓
Dense Layer (64 units) + ReLU + Dropout(0.2)
    ↓
Dense Layer (32 units) + ReLU
    ↓
Output Layer (1 unit) - SOH prediction
```

### Key Features

1. **Input Features** (6 total):
   - cycle_count
   - avg_temperature
   - charge_rate
   - discharge_rate
   - depth_of_discharge
   - internal_resistance

2. **Activation Function**: ReLU (Rectified Linear Unit)
3. **Regularization**: Dropout (20%) on first two hidden layers
4. **Loss Function**: Mean Squared Error (MSE)
5. **Optimizer**: Adam with learning rate 0.001

## Why Deep Learning for Battery Prediction?

### Advantages over Random Forest

1. **Non-linear Interactions**: Can learn complex relationships between temperature, charge rate, and degradation
2. **Feature Learning**: Automatically discovers relevant feature combinations
3. **Scalability**: Can handle larger datasets efficiently
4. **Continuous Learning**: Can be retrained incrementally with new data

### When to Use DNN vs Random Forest

**Use DNN when:**
- You have large datasets (>10,000 samples)
- Complex non-linear relationships exist
- You need incremental learning
- You want to experiment with architecture changes

**Use Random Forest when:**
- You have smaller datasets (<5,000 samples)
- You need fast training
- Interpretability is critical
- You want robust performance without tuning

## Training the Model

### Quick Start

```bash
# Install PyTorch
pip install torch

# Run the DNN training pipeline
python -m src.pipelines.train_dnn_pipeline
```

### Configuration

Edit `configs/params.yaml` to adjust hyperparameters:

```yaml
dnn:
  hidden_dims: [128, 64, 32]      # Size of hidden layers
  dropout_rate: 0.2               # Dropout probability
  learning_rate: 0.001            # Adam learning rate
  batch_size: 32                  # Mini-batch size
  epochs: 200                     # Maximum epochs
  early_stop_patience: 15         # Early stopping patience
```

### Training Process

The training pipeline:

1. **Data Preparation**
   - Generates synthetic battery data
   - Cleans and validates
   - Splits into train/val/test (70/10/20)

2. **Feature Scaling**
   - Uses StandardScaler (CRITICAL for neural networks!)
   - Normalizes all features to mean=0, std=1
   - Scaler is saved for inference

3. **Training Loop**
   - Mini-batch gradient descent
   - Validation monitoring
   - Early stopping to prevent overfitting
   - Best model saved based on validation loss

4. **MLflow Tracking**
   - Logs all hyperparameters
   - Records train/val metrics
   - Saves model artifacts
   - Saves scaler parameters

5. **Evaluation**
   - Final test set evaluation
   - RMSE, MAE, R² metrics
   - Bucket classification report

## Model Artifacts

After training, you'll find:

```
artifacts/
├── dnn_model.pth           # PyTorch model state dict
├── dnn_scaler.joblib       # StandardScaler for feature scaling
└── feature_names.txt       # List of input features
```

## Making Predictions

### Option 1: Using the Training Script Functions

```python
from src.models.train_dnn import load_model_for_inference, predict
import pandas as pd

# Load model and scaler
model, scaler = load_model_for_inference(
    "artifacts/dnn_model.pth",
    "artifacts/dnn_scaler.joblib"
)

# Prepare input data
data = pd.DataFrame([{
    "cycle_count": 500,
    "avg_temperature": 30.0,
    "charge_rate": 1.2,
    "discharge_rate": 1.0,
    "depth_of_discharge": 70.0,
    "internal_resistance": 0.08
}])

# Make prediction
soh_prediction = predict(model, scaler, data)
print(f"Predicted SOH: {soh_prediction[0]:.2f}%")
```

### Option 2: Manual Prediction

```python
import torch
import joblib
from src.models.train_dnn import BatteryHealthDNN

# Load model
model = BatteryHealthDNN()
model.load_state_dict(torch.load("artifacts/dnn_model.pth"))
model.eval()

# Load scaler
scaler = joblib.load("artifacts/dnn_scaler.joblib")

# Prepare input (6 features in order)
X = [[500, 30.0, 1.2, 1.0, 70.0, 0.08]]  # Example

# Scale and predict
X_scaled = scaler.transform(X)
X_tensor = torch.FloatTensor(X_scaled)

with torch.no_grad():
    prediction = model(X_tensor).numpy()[0][0]

print(f"Predicted SOH: {prediction:.2f}%")
```

## Performance Tips

### 1. Hyperparameter Tuning

Key parameters to experiment with:

- **learning_rate**: Try [0.0001, 0.001, 0.01]
- **hidden_dims**: Try [[256, 128, 64], [64, 32], [512, 256, 128]]
- **dropout_rate**: Try [0.1, 0.2, 0.3, 0.5]
- **batch_size**: Try [16, 32, 64, 128]

### 2. Avoiding Overfitting

Signs of overfitting:
- Train RMSE much lower than Val RMSE
- Val loss increases while train loss decreases

Solutions:
- Increase dropout_rate
- Reduce model size (fewer/smaller hidden layers)
- Add more training data
- Increase early_stop_patience

### 3. Improving Convergence

If training is unstable:
- Reduce learning_rate (try 0.0001)
- Increase batch_size
- Add batch normalization (requires code modification)

## Monitoring Training with MLflow

```bash
# View experiment results
mlflow ui --backend-store-uri ./mlruns --port 5000

# Then open: http://localhost:5000
```

In MLflow UI, you can:
- Compare DNN vs Random Forest performance
- Track hyperparameter experiments
- Download model artifacts
- View training curves

## Advanced: Customizing the Architecture

Edit `src/models/train_dnn.py` to modify the architecture:

### Example 1: Add Batch Normalization

```python
class BatteryHealthDNN(nn.Module):
    def __init__(self, input_dim=6, hidden_dims=[128, 64, 32], dropout_rate=0.2):
        super(BatteryHealthDNN, self).__init__()

        layers = []
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))  # Add this
            layers.append(nn.ReLU())
            if i < 2:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
```

### Example 2: Add Residual Connections

For deeper networks, residual connections can help:

```python
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.fc(x))
```

### Example 3: Different Activation Functions

Try LeakyReLU, ELU, or GELU:

```python
layers.append(nn.LeakyReLU(negative_slope=0.01))  # Instead of ReLU
```

## Comparison: DNN vs Random Forest

### Expected Performance

Based on the synthetic dataset:

| Metric | Random Forest | DNN (Expected) |
|--------|---------------|----------------|
| Train RMSE | ~0.79 | ~0.5-1.0 |
| Val RMSE | ~2.15 | ~1.5-2.5 |
| Test RMSE | ~2.08 | ~1.5-2.5 |
| Training Time | ~5 seconds | ~1-2 minutes |
| Inference Time | Fast | Very Fast |

### Trade-offs

| Aspect | Random Forest | DNN |
|--------|--------------|-----|
| Training Speed | ⚡⚡⚡ Fast | ⚡⚡ Moderate |
| Inference Speed | ⚡⚡⚡ Fast | ⚡⚡⚡ Very Fast |
| Memory Usage | 💾💾 Moderate | 💾 Low |
| Interpretability | 🔍🔍🔍 High | 🔍 Low |
| Hyperparameter Sensitivity | 🎯🎯 Low | 🎯🎯🎯 High |
| Data Efficiency | 📊📊📊 High | 📊📊 Moderate |

## Troubleshooting

### Issue: Training loss is NaN

**Cause**: Exploding gradients

**Solution**:
- Reduce learning rate (try 0.0001)
- Add gradient clipping in training loop
- Check for data scaling issues

### Issue: Model not improving

**Cause**: Learning rate too high/low, or poor initialization

**Solution**:
- Try different learning rates [0.0001, 0.001, 0.01]
- Ensure StandardScaler is applied
- Check data quality

### Issue: Overfitting severely

**Cause**: Model too complex for dataset size

**Solution**:
- Increase dropout_rate to 0.3-0.5
- Use smaller network [64, 32]
- Get more training data

### Issue: PyTorch installation failed

**Solution**:
```bash
# For CPU-only installation
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Or use conda
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```

## Next Steps

1. **Experiment with hyperparameters** in `configs/params.yaml`
2. **Try different architectures** by modifying `train_dnn.py`
3. **Compare with Random Forest** using MLflow UI
4. **Deploy the best model** to the FastAPI service
5. **Collect real battery data** to replace synthetic data

## References

- PyTorch Documentation: https://pytorch.org/docs/
- MLflow Documentation: https://mlflow.org/docs/
- Battery Health Prediction Papers:
  - "Deep Learning for Lithium-Ion Battery SOH Prediction"
  - "Neural Network Approaches for Battery Degradation Modeling"

---

For questions or issues, please refer to the main README.md or open an issue in the repository.
