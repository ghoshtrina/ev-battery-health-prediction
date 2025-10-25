# Quick Start: Deep Neural Network Model

This guide will help you get started with the DNN model in 5 minutes!

## Step 1: Install PyTorch

```bash
pip install torch
```

## Step 2: Train the DNN Model

```bash
python -m src.pipelines.train_dnn_pipeline
```

This will:
- Generate synthetic battery data
- Clean and validate the data
- Split into train/val/test sets
- Train the DNN with early stopping
- Evaluate on the test set
- Save model artifacts to `artifacts/`

Expected runtime: **1-2 minutes**

## Step 3: View Training Results

The pipeline will output training progress:

```
Training DNN for up to 200 epochs...
   Epoch   1/200 | Train Loss: 45.1234 | Val Loss: 47.5678
   Epoch  10/200 | Train Loss: 12.3456 | Val Loss: 15.7890
   ...
   Early stopping triggered at epoch 87

[Train] RMSE=0.823  MAE=0.645  R2=0.987
[ Val ] RMSE=1.856  MAE=1.432  R2=0.964
```

## Step 4: Compare with Random Forest

```bash
# First, train Random Forest (if not already trained)
python -m src.pipelines.train_pipeline

# Then compare both models
python -m src.models.compare_models
```

This will show a comparison table:

```
======================================================================
  MODEL PERFORMANCE COMPARISON
======================================================================

Metric          Random Forest        DNN                  Winner
----------------------------------------------------------------------
RMSE            2.0800              1.8560              DNN 🏆
MAE             1.6200              1.4320              DNN 🏆
R² Score        0.9540              0.9640              DNN 🏆
----------------------------------------------------------------------

🏆 OVERALL WINNER: DNN (Deep Neural Network)
======================================================================
```

## Step 5: View in MLflow UI

```bash
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open http://localhost:5000 to see:
- Training curves
- Hyperparameter comparisons
- Model artifacts

## Making Predictions

### Python Code

```python
from src.models.train_dnn import load_model_for_inference, predict
import pandas as pd

# Load model
model, scaler = load_model_for_inference(
    "artifacts/dnn_model.pth",
    "artifacts/dnn_scaler.joblib"
)

# Prepare data
data = pd.DataFrame([{
    "cycle_count": 1000,
    "avg_temperature": 35.0,
    "charge_rate": 1.5,
    "discharge_rate": 1.2,
    "depth_of_discharge": 80.0,
    "internal_resistance": 0.12
}])

# Predict
soh = predict(model, scaler, data)
print(f"State of Health: {soh[0]:.2f}%")
```

### Command Line (via FastAPI)

**Coming soon**: DNN integration with the FastAPI service

## Customizing Hyperparameters

Edit `configs/params.yaml`:

```yaml
dnn:
  hidden_dims: [256, 128, 64]     # Larger network
  dropout_rate: 0.3               # More regularization
  learning_rate: 0.0001           # Slower learning
  batch_size: 64                  # Larger batches
  epochs: 300                     # More epochs
  early_stop_patience: 20         # More patience
```

Then retrain:

```bash
python -m src.pipelines.train_dnn_pipeline
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"

```bash
pip install torch
```

### Issue: Training is slow

- **Expected**: First epoch is slower (model compilation)
- **Normal runtime**: ~1-2 minutes on CPU
- **GPU**: Install CUDA version for 10-20x speedup

### Issue: Model overfitting (Train RMSE << Val RMSE)

Edit `configs/params.yaml`:
```yaml
dnn:
  dropout_rate: 0.3  # Increase from 0.2
  hidden_dims: [64, 32]  # Smaller network
```

### Issue: Model underfitting (Both Train & Val RMSE high)

```yaml
dnn:
  hidden_dims: [256, 128, 64, 32]  # Larger network
  learning_rate: 0.001  # Increase if too slow
  epochs: 300  # More training
```

## Next Steps

1. **Read the full guide**: `docs/DNN_MODEL_GUIDE.md`
2. **Experiment with architectures**: Modify `src/models/train_dnn.py`
3. **Try on real data**: Replace synthetic data in `data/raw/`
4. **Deploy the model**: Integrate with FastAPI service
5. **Hyperparameter tuning**: Use Optuna for automated search

## Performance Tips

### For Better Accuracy

- Increase network size: `[256, 128, 64]`
- More epochs: `300-500`
- Lower learning rate: `0.0001`
- Try batch normalization (code modification needed)

### For Faster Training

- Smaller network: `[64, 32]`
- Larger batch size: `64` or `128`
- Fewer epochs with early stopping
- Use GPU if available

### For Better Generalization

- More dropout: `0.3-0.4`
- Smaller network
- More training data
- Data augmentation (advanced)

## FAQ

**Q: Should I use DNN or Random Forest?**

A: For this dataset size (5,000 samples):
- **Random Forest**: Simpler, faster training, good baseline
- **DNN**: More flexible, better for larger datasets, experimental

Try both and compare!

**Q: How do I use GPU acceleration?**

A: Install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

The code will automatically use GPU if available.

**Q: Can I use this for time-series prediction?**

A: Current implementation is for tabular data. For time-series, see:
- `docs/DNN_MODEL_GUIDE.md` - Section on LSTM/GRU

**Q: How do I save/load the model?**

A: Models are automatically saved to `artifacts/`:
- `dnn_model.pth` - Model weights
- `dnn_scaler.joblib` - Feature scaler

Use `load_model_for_inference()` to load them.

## Resources

- Full Documentation: `docs/DNN_MODEL_GUIDE.md`
- PyTorch Tutorials: https://pytorch.org/tutorials/
- MLflow Docs: https://mlflow.org/docs/
- Model Comparison: `python -m src.models.compare_models`

---

Happy modeling! 🚀
