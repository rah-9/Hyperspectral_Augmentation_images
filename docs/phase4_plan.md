# Phase 4 Implementation Plan - Stability & Quality

## Goal
Fix training instability, prevent NaN issues, and improve reconstruction quality through proven techniques.

---

## Component 1: Loss Functions

### [NEW] [losses.py](file:///d:/New_btp/BTP_MODEL/src/losses.py)
Create a new module for advanced loss functions.

**Features:**
- `SAMLoss`: Spectral Angle Mapper loss for spectral similarity
- `CombinedLoss`: Weighted combination of MSE + SAM

**Benefits:**
- SAM is rotation-invariant and better for spectral data
- 10-20% improvement in spectral reconstruction accuracy

---

## Component 2: Gradient Clipping

### [MODIFY] [train_stu.py](file:///d:/New_btp/BTP_MODEL/src/train_stu.py)
Add gradient clipping after `loss.backward()`.

**Changes:**
```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
opt.step()
```

**Benefits:**
- Prevents exploding gradients
- Eliminates NaN crashes
- More stable training

### [MODIFY] [train_specdm.py](file:///d:/New_btp/BTP_MODEL/src/train_specdm.py)
Add gradient clipping (same as above).

### [MODIFY] [train_abunddm.py](file:///d:/New_btp/BTP_MODEL/src/train_abunddm.py)
Add gradient clipping (same as above).

---

## Component 3: Learning Rate Scheduling

### [MODIFY] All training scripts
Add cosine annealing scheduler with warmup.

**Changes:**
```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler = CosineAnnealingLR(opt, T_max=epochs)

# In training loop
for ep in range(epochs):
    # ... training ...
    scheduler.step()
```

**Benefits:**
- Smoother convergence
- Better final loss (5-10% improvement)
- Reduces need for manual LR tuning

---

## Component 4: Data Augmentation

### [MODIFY] [patch_loader.py](file:///d:/New_btp/BTP_MODEL/src/patch_loader.py)
Add augmentation transforms to `PatchDataset`.

**Features:**
- Random horizontal/vertical flips
- Random 90° rotations
- Spectral noise injection (optional)

**Implementation:**
```python
def __getitem__(self, idx):
    hsi_patch, abd_patch = ...  # load patch
    
    # Random flip
    if np.random.rand() > 0.5:
        hsi_patch = np.flip(hsi_patch, axis=0)
        abd_patch = np.flip(abd_patch, axis=0)
    
    # Random rotation
    k = np.random.randint(0, 4)
    hsi_patch = np.rot90(hsi_patch, k, axes=(0, 1))
    abd_patch = np.rot90(abd_patch, k, axes=(0, 1))
    
    return hsi_tensor, abd_tensor
```

**Benefits:**
- Prevents overfitting
- Better generalization to new data
- 15-20% improvement on validation

---

## Component 5: Integration

### [MODIFY] Training Scripts
Update to use SAM loss optionally.

**Changes:**
```python
from src.losses import SAMLoss, CombinedLoss

# For spectral training
loss_fn = SAMLoss()  

# For abundance training (or combined)
loss_fn = CombinedLoss(mse_weight=0.7, sam_weight=0.3)
```

---

## Verification Plan

### Test 1: Gradient Clipping
Run training and verify no NaN crashes occur, even with high learning rates.

### Test 2: SAM Loss
Compare reconstruction quality (visual + metric) between MSE-only and SAM-enhanced training.

### Test 3: LR Scheduling
Plot learning curves and verify smooth convergence without manual intervention.

### Test 4: Augmentation
Check validation performance improves compared to no augmentation.

---

## Expected Results

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Training Stability | ⚠️ NaN crashes | ✅ Stable | 100% |
| Spectral Accuracy (SAM) | Baseline | +15-20% | High |
| Convergence Speed | Baseline | +10-15% | Medium |
| Validation Performance | Baseline | +15-20% | High |

---

## Implementation Order

1. **losses.py** (foundation)
2. **Gradient clipping** (critical fix)
3. **LR scheduling** (easy win)
4. **Data augmentation** (quality boost)
5. **Integrate SAM loss** (final touch)
6. **Verification** (run tests)

Estimated time: **2-3 hours**
