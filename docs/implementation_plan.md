# Implementation Plan - UniMix-Diff Upgrades

## Goal
Upgrade the UniMix-Diff project with state-of-the-art features: DDIM sampling for speed, enhanced UNet architectures for quality, and CNN-based STU for spatial awareness.

## User Review Required
> [!NOTE]
> **Integration Focus**: The primary goal is to ensure the new **CNN-STU** (Phase 3) and **ResUNets** (Phase 2) work seamlessly together.
> *   **Compatibility**: Both models will operate on the same tensor shapes `(Batch, R, H, W)`.
> *   **Legacy**: We will not prioritize backward compatibility for `stu.pth`, as the new pipeline is the future.

## Proposed Changes

### Phase 1: Efficiency & Scalability (Foundation)
This phase focuses on speeding up inference and enabling training on large datasets.

#### [MODIFY] [ddpm.py](file:///d:/New_btp/BTP_MODEL/src/diffusion/ddpm.py)
- Add `ddim_sample` method to `SimpleDDPM` class.
- Implement deterministic DDIM update rule.
- Allow strided sampling (e.g., simulate 100 steps in 10 steps).

#### [MODIFY] [semiblind_sampler.py](file:///d:/New_btp/BTP_MODEL/src/semiblind_sampler.py)
- Update `semiblind_run` to use DDIM sampling for the diffusion steps.
- Add `ddim_eta` parameter (0.0 for deterministic).

#### [NEW] [patch_loader.py](file:///d:/New_btp/BTP_MODEL/src/utils/patch_loader.py)
- Create `PatchDataset` class.
- Implement `__getitem__` to return random `(C, PatchSize, PatchSize)` crops.
- Support on-the-fly cropping to avoid memory spikes.

### Phase 2: Enhanced Model Architecture
This phase upgrades the "brains" of the diffusion models.

#### [NEW] [blocks.py](file:///d:/New_btp/BTP_MODEL/src/models/blocks.py)
- Implement `ResBlock` (Conv -> GN -> SiLU -> Conv -> GN -> SiLU).
- Implement `AttentionBlock` (Self-Attention for spatial/spectral context).
- Implement `SinusoidalPositionEmbeddings`.

#### [MODIFY] [abund_unet2d.py](file:///d:/New_btp/BTP_MODEL/src/models/abund_unet2d.py)
- Replace `Tiny2DUNet` with `ResUNet2D`.
- Use `ResBlock` and `AttentionBlock` in the down/up paths.

#### [MODIFY] [spec_unet1d.py](file:///d:/New_btp/BTP_MODEL/src/models/spec_unet1d.py)
- Replace `Tiny1DUNet` with `ResUNet1D`.
- Adapt blocks for 1D operations.

### Phase 3: Spatial-Spectral STU (Re-added)
This phase introduces a powerful CNN unmixer while keeping the old one available.

#### [NEW] [stu_cnn.py](file:///d:/New_btp/BTP_MODEL/src/models/stu_cnn.py)
- Implement `HybridSTU` (3D CNN + 2D CNN).
- Input: `(Batch, Bands, H, W)` -> Output: `(Batch, R, H, W)`.

#### [MODIFY] [train_stu.py](file:///d:/New_btp/BTP_MODEL/src/train_stu.py)
- Add `--model_type` argument.
- If `cnn`, use `HybridSTU` and `PatchDataset`.
- If `mlp`, use `TinySTU` and flat pixels (legacy behavior).

## Verification Plan

### Automated Tests
- **Shape Checks**: Create `tests/test_shapes.py` to verify forward passes of new models.
- **Loader Test**: Verify `PatchDataset` returns correct shapes and augmentations.

### Manual Verification
1. **DDIM Speedup**: Run inference with `T=100` (DDPM) vs `T=10` (DDIM) and compare time/quality.
2. **Compatibility Check**: Run `run_all.py --model_type mlp` to confirm old checkpoints still work.
