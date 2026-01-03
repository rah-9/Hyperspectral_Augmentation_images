import sys
sys.path.insert(0, '.')
import torch
import os
from src.models.stu_cnn import HybridSTU
from src.train_stu import train_stu
from src.patch_loader import PatchDataset

def verify_phase3():
    print("--- Verifying Phase 3: Dual Mode STU ---")
    device = 'cpu'
    
    # 1. Verify HybridSTU Forward
    print("\nTesting HybridSTU Forward...")
    try:
        model = HybridSTU(B=200, R=3).to(device)
        # Input: (Batch, B, H, W)
        x = torch.randn(2, 200, 32, 32).to(device)
        out = model(x)
        print(f"Input: {x.shape} -> Output: {out.shape}")
        if out.shape == (2, 3, 32, 32):
            print("HybridSTU Shape Check: PASSED")
        else:
            print("HybridSTU Shape Check: FAILED")
    except Exception as e:
        print(f"HybridSTU Failed: {e}")

    # 2. Verify Train STU (CNN Mode)
    print("\nTesting Train STU (CNN Mode)...")
    try:
        # Use existing Indian Pines mat file
        data_path = r'D:\New_btp\BTP_MODEL\data\synthetic\Indian_pines_corrected.mat'
        
        train_stu(epochs=1, device=device, data_path=data_path, model_type='cnn', samples_per_epoch=10)
        if os.path.exists('checkpoints/stu_cnn.pth'):
            print("CNN Training Check: PASSED")
        else:
            print("CNN Training Check: FAILED (No checkpoint)")
    except Exception as e:
        print(f"CNN Training Failed: {e}")

    # 3. Verify Train STU (MLP Mode)
    print("\nTesting Train STU (MLP Mode)...")
    try:
        # Use existing Indian Pines mat file
        data_path = r'D:\New_btp\BTP_MODEL\data\synthetic\Indian_pines_corrected.mat'
        train_stu(epochs=1, device=device, data_path=data_path, model_type='mlp')
        if os.path.exists('checkpoints/stu.pth'):
            print("MLP Training Check: PASSED")
        else:
            print("MLP Training Check: FAILED (No checkpoint)")
    except Exception as e:
        print(f"MLP Training Failed: {e}")

if __name__ == '__main__':
    verify_phase3()
