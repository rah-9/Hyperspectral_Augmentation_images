# Phase 5 Implementation - Monitoring & Evaluation

## ✅ Completed Features

### 1. Metrics Module (`src/metrics.py`)
Created comprehensive evaluation metrics:
- **PSNR** (Peak Signal-to-Noise Ratio): Image quality metric
- **SSIM** (Structural Similarity Index): Perceptual quality
- **SAM** (Spectral Angle Mapper): Spectral similarity
- **RMSE, MAE**: Basic error metrics
- **`compute_all_metrics()`**: Convenience function for all metrics

**Usage:**
```python
from src.metrics import compute_all_metrics

metrics = compute_all_metrics(prediction, target)
print(f"PSNR: {metrics['psnr']:.2f} dB")
print(f"SSIM: {metrics['ssim']:.4f}")
print(f"SAM: {metrics['sam']:.4f} rad")
```

### 2. Tensorboard Logging
Added real-time logging to all training scripts:
- **Loss curves**: Track training progress
- **Learning rate**: Monitor cosine decay
- **Separate logs** for each model (stu_cnn, stu_mlp, specdm, abunddm)

**View logs:**
```bash
tensorboard --logdir=runs
```
Then open http://localhost:6006 in your browser.

---

## 📊 What You Can Now Track

### During Training:
1.  **Loss convergence**: See if models are improving
2.  **Learning rate decay**: Verify cosine annealing
3.  **Overfitting detection**: Compare train vs validation (if added)
4.  **Cross-model comparison**: See which model needs more training

### After Training:
1.  **Reconstruction quality**: PSNR, SSIM scores
2.  **Spectral accuracy**: SAM angles
3.  **Error analysis**: RMSE, MAE

---

## 🎯 How to Use

### 1. Run Training (Tensorboard will log automatically):
```bash
python run_all.py --input data/synthetic/Indian_pines_corrected.mat --device cuda --model_type cnn --ddim_steps 20
```

### 2. Launch Tensorboard:
```bash
tensorboard --logdir=runs
```

### 3. Evaluate Results:
```python
from src.metrics import compute_all_metrics
import torch

# After inference
pred = ...  # your prediction
target = ...  # ground truth

metrics = compute_all_metrics(pred, target)
for name, value in metrics.items():
    print(f"{name}: {value:.6f}")
```

---

## 📈 Expected Impact

| Feature | Benefit |
|---------|---------|
| Metrics Module | Quantitative quality assessment |
| Tensorboard | Real-time training visualization |
| Loss Logging | Early problem detection |
| LR Logging | Verify scheduler working |

---

## ✅ Verification

To verify Phase 5 is working:
1. Run training - you should see `runs/` directory created
2. Launch Tensorboard - you should see loss/LR curves
3. Test metrics module with sample data

---

## 🚀 What's Next?

**Phase 6: Speed & Efficiency**
- DPM-Solver (10x faster sampling)
- Mixed Precision (50% less VRAM)
- Optimized data loading
- EMA (smoother weights)

Ready to implement Phase 6?
