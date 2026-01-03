# evaluate_model.py
"""
Evaluate the UniMix-Diff model using comprehensive metrics.
Computes: MSE, RMSE, PSNR, SSIM, SAM

Usage:
    python evaluate_model.py --input data/synthetic/salinas.mat --device cuda --ddim_steps 20 --model_type cnn
"""
import argparse
import numpy as np
import torch
from src.semiblind_sampler import semiblind_run
from src.metrics import compute_all_metrics, psnr, spectral_angle_mapper
from src.utils import load_synthetic

def evaluate():
    parser = argparse.ArgumentParser(description='Evaluate UniMix-Diff model')
    parser.add_argument('--input', type=str, required=True, help='Path to .mat file')
    parser.add_argument('--device', type=str, default='cuda', help='cuda or cpu')
    parser.add_argument('--ddim_steps', type=int, default=20, help='Number of DDIM steps')
    parser.add_argument('--model_type', type=str, default='cnn', choices=['mlp', 'cnn'])
    args = parser.parse_args()
    
    print("=" * 60)
    print("UniMix-Diff Model Evaluation")
    print("=" * 60)
    print(f"Input: {args.input}")
    print(f"Device: {args.device}")
    print(f"DDIM Steps: {args.ddim_steps}")
    print(f"Model Type: {args.model_type}")
    print("=" * 60)
    
    # Load ground truth
    print("\n[1] Loading ground truth data...")
    hsis, abds, E_gt = load_synthetic(args.input)
    Y_gt = hsis[0]  # (H, W, B)
    A_gt = abds[0]  # (H, W, R)
    print(f"    HSI shape: {Y_gt.shape}")
    print(f"    Abundance shape: {A_gt.shape}")
    print(f"    Endmembers shape: {E_gt.shape}")
    
    # Run inference
    print("\n[2] Running semiblind sampler...")
    A_pred, S_pred, Y_recon = semiblind_run(
        data_path=args.input,
        device=args.device,
        ddim_steps=args.ddim_steps,
        model_type=args.model_type
    )
    
    # Evaluate
    print("\n[3] Computing metrics...")
    print("=" * 60)
    
    # --- Reconstruction Metrics ---
    print("\n📊 RECONSTRUCTION QUALITY (Y = A × S)")
    Y_pred = torch.from_numpy(Y_recon).float()
    Y_target = torch.from_numpy(Y_gt).float()
    
    mse_recon = torch.mean((Y_pred - Y_target) ** 2).item()
    rmse_recon = np.sqrt(mse_recon)
    psnr_recon = psnr(Y_pred, Y_target).item()
    
    print(f"    MSE:  {mse_recon:.6f}")
    print(f"    RMSE: {rmse_recon:.6f}")
    print(f"    PSNR: {psnr_recon:.2f} dB")
    
    # --- Abundance Metrics ---
    print("\n📊 ABUNDANCE MAP QUALITY")
    A_pred_t = torch.from_numpy(A_pred).float()
    A_gt_t = torch.from_numpy(A_gt).float()
    
    mse_abd = torch.mean((A_pred_t - A_gt_t) ** 2).item()
    rmse_abd = np.sqrt(mse_abd)
    
    print(f"    MSE:  {mse_abd:.6f}")
    print(f"    RMSE: {rmse_abd:.6f}")
    
    # --- Endmember Metrics ---
    print("\n📊 ENDMEMBER SPECTRA QUALITY")
    S_pred_t = torch.from_numpy(S_pred).float()
    S_gt_t = torch.from_numpy(E_gt).float()
    
    mse_spec = torch.mean((S_pred_t - S_gt_t) ** 2).item()
    rmse_spec = np.sqrt(mse_spec)
    sam_spec = spectral_angle_mapper(S_pred_t, S_gt_t).item()
    sam_deg = np.degrees(sam_spec)
    
    print(f"    MSE:  {mse_spec:.6f}")
    print(f"    RMSE: {rmse_spec:.6f}")
    print(f"    SAM:  {sam_spec:.4f} rad ({sam_deg:.2f}°)")
    
    # --- Summary ---
    print("\n" + "=" * 60)
    print("📋 EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Reconstruction PSNR: {psnr_recon:.2f} dB", end="")
    if psnr_recon > 30:
        print(" ✅ (Good)")
    elif psnr_recon > 25:
        print(" ⚠️ (Fair)")
    else:
        print(" ❌ (Poor)")
    
    print(f"  Abundance RMSE:      {rmse_abd:.4f}", end="")
    if rmse_abd < 0.1:
        print(" ✅ (Good)")
    elif rmse_abd < 0.2:
        print(" ⚠️ (Fair)")
    else:
        print(" ❌ (Poor)")
    
    print(f"  Endmember SAM:       {sam_deg:.2f}°", end="")
    if sam_deg < 5:
        print(" ✅ (Good)")
    elif sam_deg < 10:
        print(" ⚠️ (Fair)")
    else:
        print(" ❌ (Poor)")
    
    print("=" * 60)
    
    # Save metrics to file
    import json
    metrics = {
        "reconstruction": {
            "mse": mse_recon,
            "rmse": rmse_recon,
            "psnr_db": psnr_recon
        },
        "abundance": {
            "mse": mse_abd,
            "rmse": rmse_abd
        },
        "endmembers": {
            "mse": mse_spec,
            "rmse": rmse_spec,
            "sam_rad": sam_spec,
            "sam_deg": sam_deg
        }
    }
    
    with open('outputs/evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print("\n✅ Metrics saved to outputs/evaluation_metrics.json")
    
    return metrics

if __name__ == '__main__':
    evaluate()
