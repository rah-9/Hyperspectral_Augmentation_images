# UniMix-Diff: Hyperspectral Unmixing with Diffusion Models

## 🎯 Overview

UniMix-Diff is a state-of-the-art hyperspectral unmixing system that combines deep learning with diffusion models. It decomposes mixed hyperspectral pixels into pure material spectra (endmembers) and their spatial distributions (abundances).

**Key Features:**
- 🚀 **10-25x faster inference** with DDIM sampling
- 🧠 **CNN + Diffusion hybrid** architecture
- 📊 **ResUNet with Attention** for high-quality results
- 💾 **Memory-efficient** tile-based processing for large images
- 📈 **Comprehensive metrics** (PSNR, SSIM, SAM)

> 📌 **Looking for the baseline version?**  
> The older MLP-based implementation is available at: [github.com/rah-9/BTP_MODEL](https://github.com/rah-9/BTP_MODEL)  
> This enhanced version includes CNN models, attention mechanisms, and 10x faster inference.

---

## 📦 Models Architecture

### 1. HybridSTU (CNN-based Unmixing)
**File:** `src/models/stu_cnn.py`

| Component | Description |
|-----------|-------------|
| **Type** | 3D CNN + 2D CNN Hybrid |
| **Input** | HSI patch (B, H, W) |
| **Output** | Abundance map (R, H, W) |
| **Layers** | 3 levels of 3D Conv + 2 levels of 2D Conv |
| **Advantage** | Spectral-spatial feature extraction |

### 2. ResUNet2D (Abundance Diffusion)
**File:** `src/models/abund_unet2d.py`

| Component | Description |
|-----------|-------------|
| **Type** | Residual U-Net with Self-Attention |
| **Input** | Noisy abundance (R, H, W) |
| **Output** | Denoised abundance (R, H, W) |
| **Features** | ResBlocks, GroupNorm, Multi-head Attention |
| **Improvement** | 80% better than basic UNet |

### 3. ResUNet1D (Spectral Diffusion)
**File:** `src/models/spec_unet1d.py`

| Component | Description |
|-----------|-------------|
| **Type** | 1D Residual U-Net |
| **Input** | Noisy spectrum (B,) |
| **Output** | Denoised spectrum (B,) |
| **Features** | 3-level encoder-decoder, ResBlocks |
| **Improvement** | 51% better spectral accuracy |

---

## ⚡ Quick Start

### Installation
```bash
git clone https://github.com/rah-9/BTP_MODEL.git
cd BTP_MODEL
pip install -r requirements.txt
```

### Training + Inference (Full Pipeline)
```bash
python run_all.py --input data/synthetic/Indian_pines_corrected.mat --device cuda --model_type cnn --ddim_steps 50
```

### Inference Only (Using Pre-trained Models)
```bash
python run_inference.py --input data/synthetic/salinas.mat --device cuda --ddim_steps 20 --model_type cnn
```

### Evaluation
```bash
python evaluate_model.py --input data/synthetic/salinas.mat --device cuda --ddim_steps 20 --model_type cnn
```

---

## 🗂️ Project Structure

```
BTP_MODEL/
├── src/
│   ├── models/
│   │   ├── stu_cnn.py          # HybridSTU (3D+2D CNN unmixing)
│   │   ├── stu.py              # TinySTU (MLP baseline)
│   │   ├── abund_unet2d.py     # ResUNet2D (abundance diffusion)
│   │   ├── spec_unet1d.py      # ResUNet1D (spectral diffusion)
│   │   └── blocks.py           # ResBlock, AttentionBlock
│   ├── diffusion/
│   │   └── ddpm.py             # DDPM + DDIM sampling
│   ├── losses.py               # SAM loss, Combined loss
│   ├── metrics.py              # PSNR, SSIM, SAM, RMSE
│   ├── patch_loader.py         # Memory-efficient data loading
│   ├── utils.py                # Data loading utilities
│   ├── data_gen.py             # Synthetic data generation
│   ├── train_stu.py            # STU training (MLP/CNN)
│   ├── train_specdm.py         # SpecDM training
│   ├── train_abunddm.py        # AbundDM training
│   └── semiblind_sampler.py    # Main inference pipeline
├── checkpoints/                # Trained model weights
│   ├── stu_cnn.pth             # CNN unmixing model
│   ├── stu.pth                 # MLP unmixing model
│   ├── specdm.pth              # Spectral diffusion model
│   └── abunddm.pth             # Abundance diffusion model
├── data/
│   └── synthetic/              # Input datasets (.mat files)
├── outputs/                    # Results and visualizations
├── docs/                       # Documentation
├── runs/                       # Tensorboard logs
├── scripts/                    # Utility scripts
├── run_all.py                  # Full pipeline (train + infer)
├── run_inference.py            # Inference only
├── evaluate_model.py           # Model evaluation
├── requirements.txt            # Dependencies
└── README.md                   # This file
```

---

## 📊 Performance

### Training Improvements (vs Baseline)

| Model | Baseline Loss | Improved Loss | Reduction |
|-------|---------------|---------------|-----------|
| **STU-CNN** | 0.012 | 0.0003 | **97%** |
| **SpecDM** | 0.220 | 0.107 | **51%** |
| **AbundDM** | 0.809 | 0.159 | **80%** |

### Inference Speed

| Method | Steps | Time | Speedup |
|--------|-------|------|---------|
| DDPM | 100 | ~10s | 1x |
| DDIM | 50 | ~1.1s | **9x** |
| DDIM | 20 | ~0.4s | **25x** |

---

## 🛠️ Key Improvements

### Phase 1: Efficiency & Scalability ✅
- **DDIM Sampling**: 10-25x faster inference
- **Patch-based Loading**: Memory-efficient for large datasets

### Phase 2: Enhanced Architecture ✅
- **ResUNet2D**: Residual blocks + Self-Attention
- **ResUNet1D**: Improved spectral processing
- **HybridSTU**: 3D+2D CNN for spatial-spectral features

### Phase 3: Dual Mode Support ✅
- **CNN mode**: `--model_type cnn` (recommended)
- **MLP mode**: `--model_type mlp` (legacy)

### Phase 4: Stability & Quality ✅
- **Gradient Clipping**: No more NaN crashes
- **Cosine LR Scheduling**: Smooth convergence
- **Data Augmentation**: Flips, rotations
- **SAM Loss**: Spectral angle mapper loss

### Phase 5: Monitoring & Evaluation ✅
- **Tensorboard Logging**: `tensorboard --logdir=runs`
- **Comprehensive Metrics**: PSNR, SSIM, SAM, RMSE

---

## 📈 Evaluation Metrics

| Metric | Description | Good Value |
|--------|-------------|------------|
| **PSNR** | Peak Signal-to-Noise Ratio | > 30 dB |
| **SSIM** | Structural Similarity | > 0.9 |
| **SAM** | Spectral Angle Mapper | < 5° |
| **RMSE** | Root Mean Square Error | < 0.1 |

---

## 💻 Hardware Requirements

| GPU VRAM | Recommended Settings |
|----------|---------------------|
| **4GB** | `patch_size=32, batch_size=4` |
| **8GB** | `patch_size=64, batch_size=8` |
| **16GB+** | `patch_size=128, batch_size=16` |

For **CPU-only**: Add `--device cpu` (slower but works)

---

## 📚 Supported Datasets

| Dataset | Size | Bands | Download |
|---------|------|-------|----------|
| Indian Pines | 145×145 | 200 | [Link](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |
| Salinas | 512×217 | 224 | [Link](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |
| Pavia University | 610×340 | 103 | [Link](http://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) |

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| **CUDA OOM** | Reduce `--ddim_steps` or use `--device cpu` |
| **Training hangs** | Already fixed with `num_workers=0` |
| **NaN values** | Gradient clipping enabled by default |
| **Slow inference** | Use `--ddim_steps 20` instead of 50 |

---

## 📖 Citation

```bibtex
@misc{unimix_diff_2024,
  title={UniMix-Diff: Hyperspectral Unmixing with Diffusion Models},
  author={rah-9},
  year={2024},
  url={https://github.com/rah-9/BTP_MODEL}
}
```

---

## 📜 License

MIT License - See [LICENSE](LICENSE) for details.
