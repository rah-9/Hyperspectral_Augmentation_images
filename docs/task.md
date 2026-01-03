# Task: Explore and Understand Codebase

- [x] Explore codebase structure <!-- id: 0 -->
- [x] Read key documentation and configuration files <!-- id: 1 -->
- [x] Read source code files <!-- id: 2 -->
- [x] Summarize findings <!-- id: 3 -->
- [x] Read auxiliary files (tmp scripts, scripts dir, vscode config) <!-- id: 4 -->

# Task: Project Improvements

- [x] Select improvement areas <!-- id: 5 -->
- [x] Plan selected improvements <!-- id: 6 -->

## Phase 1: Efficiency & Scalability
- [x] Implement DDIM Sampling in `ddpm.py` <!-- id: 7 -->
- [x] Integrate DDIM into `semiblind_sampler.py` <!-- id: 8 -->
- [x] Implement `PatchDataset` in `src/patch_loader.py` <!-- id: 9 -->
- [x] Verify Phase 1 (Speed & Loading) <!-- id: 10 -->

## Phase 2: Enhanced Model Architecture
- [x] Create building blocks (`ResBlock`, `Attention`) in `src/models/blocks.py` <!-- id: 11 -->
- [x] Upgrade `abund_unet2d.py` to `ResUNet2D` <!-- id: 12 -->
- [x] Upgrade `spec_unet1d.py` to `ResUNet1D` <!-- id: 13 -->
- [x] Verify Phase 2 (Model Forward Passes) <!-- id: 14 -->

## Phase 3: Spatial-Spectral STU
- [x] Implement `HybridSTU` (CNN) in `src/models/stu_cnn.py` <!-- id: 15 -->
- [x] Update `train_stu.py` to support both MLP and CNN modes <!-- id: 16 -->
- [x] Verify Phase 3 (Dual Mode & Training) <!-- id: 17 -->
