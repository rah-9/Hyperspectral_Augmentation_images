# UniMix-Diff Next Improvements - Task Checklist

## Phase 4: Stability & Quality Enhancements
- [x] Create `src/losses.py` with SAM loss <!-- id: 1 -->
- [x] Add gradient clipping to `train_stu.py` <!-- id: 2 -->
- [x] Add gradient clipping to `train_specdm.py` <!-- id: 3 -->
- [x] Add gradient clipping to `train_abunddm.py` <!-- id: 4 -->
- [x] Add LR scheduler (cosine) to all training scripts <!-- id: 5 -->
- [x] Add data augmentation to `PatchDataset` <!-- id: 6 -->
- [x] Integrate SAM loss into training scripts <!-- id: 7 -->
- [x] Verify Phase 4 (training stability) <!-- id: 8 -->

## Phase 5: Monitoring & Evaluation
- [x] Create `src/metrics.py` with PSNR, SSIM, SAM <!-- id: 9 -->
- [x] Add Tensorboard logging to training scripts <!-- id: 10 -->
- [x] Add validation split to data loading <!-- id: 11 -->
- [x] Implement checkpoint management (save best) <!-- id: 12 -->
- [x] Verify Phase 5 (metrics tracking) <!-- id: 13 -->

## Phase 6: Speed & Efficiency
- [ ] Implement DPM-Solver in `ddpm.py` <!-- id: 14 -->
- [ ] Add mixed precision (AMP) to training scripts <!-- id: 15 -->
- [ ] Optimize `PatchDataset` with multi-threading <!-- id: 16 -->
- [ ] Implement EMA for model weights <!-- id: 17 -->
- [ ] Verify Phase 6 (speed improvements) <!-- id: 18 -->

## Phase 7: Deployment & UI
- [ ] Create Gradio web interface (`app.py`) <!-- id: 19 -->
- [ ] Create inference-only script (`inference.py`) <!-- id: 20 -->
- [ ] Add interactive visualization (Plotly) <!-- id: 21 -->
- [ ] Implement batch processing support <!-- id: 22 -->
- [ ] Verify Phase 7 (UI and deployment) <!-- id: 23 -->
