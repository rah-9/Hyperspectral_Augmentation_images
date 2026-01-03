import sys
sys.path.insert(0, '.')
import time
import torch
import numpy as np
from src.patch_loader import PatchDataset
from src.diffusion.ddpm import SimpleDDPM
from src.models.abund_unet2d import Tiny2DUNet

def verify_loader():
    print("--- Verifying PatchDataset ---")
    try:
        # Use the user-specified .mat file
        data_path = r'D:\New_btp\BTP_MODEL\data\synthetic\Indian_pines_corrected.mat'
        # Patch size 33 to match odd dimensions required by Tiny2DUNet
        ds = PatchDataset(data_path, patch_size=33, samples_per_epoch=10)
        print(f"Dataset length: {len(ds)}")
        hsi, abd = ds[0]
        print(f"Sample shapes: HSI {hsi.shape}, Abd {abd.shape}")
        if hsi.shape[1:] == (33, 33) and abd.shape[1:] == (33, 33):
            print("Shape check PASSED")
        else:
            print("Shape check FAILED")
    except Exception as e:
        print(f"Loader failed: {e}")

def verify_ddim():
    print("\n--- Verifying DDIM Speedup ---")
    device = 'cpu'
    model = Tiny2DUNet(R=3, ch=32).to(device)
    ddpm = SimpleDDPM(model, T=100, device=device)
    
    x = torch.randn(1, 3, 33, 33).to(device)
    
    # DDPM
    start = time.time()
    for t in range(99, -1, -1):
        with torch.no_grad():
            x_t = ddpm.reverse_sample(x, t)
    ddpm_time = time.time() - start
    print(f"DDPM (100 steps): {ddpm_time:.4f}s")
    
    # DDIM
    start = time.time()
    steps = 10
    t_seq = np.linspace(99, 0, steps).astype(int)
    t_seq = np.flip(t_seq)
    for i in range(len(t_seq)):
        t = t_seq[i]
        t_prev = t_seq[i+1] if i < len(t_seq)-1 else -1
        with torch.no_grad():
            x_t = ddpm.ddim_reverse_sample(x, t, t_prev)
    ddim_time = time.time() - start
    print(f"DDIM (10 steps): {ddim_time:.4f}s")
    
    print(f"Speedup: {ddpm_time/ddim_time:.2f}x")

if __name__ == '__main__':
    verify_loader()
    verify_ddim()
