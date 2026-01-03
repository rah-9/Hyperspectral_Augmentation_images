import sys
sys.path.insert(0, '.')
import torch
from src.models.abund_unet2d import ResUNet2D
from src.models.spec_unet1d import ResUNet1D

def verify_phase2():
    device = 'cpu'
    print("--- Verifying Phase 2: Enhanced Architectures ---")
    
    # 1. Verify ResUNet2D
    print("\nTesting ResUNet2D...")
    try:
        model2d = ResUNet2D(R=3, ch=32).to(device)
        # Input: (Batch, R, H, W)
        x = torch.randn(2, 3, 64, 64).to(device)
        t = torch.randint(0, 100, (2,)).to(device)
        out = model2d(x, t)
        print(f"Input: {x.shape} -> Output: {out.shape}")
        if out.shape == x.shape:
            print("ResUNet2D Shape Check: PASSED")
        else:
            print("ResUNet2D Shape Check: FAILED")
    except Exception as e:
        print(f"ResUNet2D Failed: {e}")

    # 2. Verify ResUNet1D
    print("\nTesting ResUNet1D...")
    try:
        model1d = ResUNet1D(B=64, ch=32).to(device)
        # Input: (Batch, B)
        x = torch.randn(2, 64).to(device)
        t = torch.randint(0, 100, (2,)).to(device)
        out = model1d(x, t)
        print(f"Input: {x.shape} -> Output: {out.shape}")
        if out.shape == x.shape:
            print("ResUNet1D Shape Check: PASSED")
        else:
            print("ResUNet1D Shape Check: FAILED")
    except Exception as e:
        print(f"ResUNet1D Failed: {e}")

if __name__ == '__main__':
    verify_phase2()
