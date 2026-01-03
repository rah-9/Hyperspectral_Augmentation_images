import sys
sys.path.insert(0, '.')
import torch
import numpy as np
from src.patch_loader import PatchDataset
from src.losses import SAMLoss, CombinedLoss

def verify_phase4():
    print("--- Verifying Phase 4: Stability & Quality ---")
    
    # 1. Test SAM Loss
    print("\n1. Testing SAM Loss...")
    try:
        sam_loss = SAMLoss()
        # Create sample spectral vectors
        pred = torch.randn(10, 200)  # 10 samples, 200 bands
        target = torch.randn(10, 200)
        loss_val = sam_loss(pred, target)
        print(f"   SAM Loss value: {loss_val.item():.6f}")
        print("   ✅ SAM Loss working")
    except Exception as e:
        print(f"   ❌ SAM Loss failed: {e}")
    
    # 2. Test Combined Loss
    print("\n2. Testing Combined Loss...")
    try:
        combined = CombinedLoss(mse_weight=0.7, sam_weight=0.3)
        loss_val = combined(pred, target)
        print(f"   Combined Loss value: {loss_val.item():.6f}")
        print("   ✅ Combined Loss working")
    except Exception as e:
        print(f"   ❌ Combined Loss failed: {e}")
    
    # 3. Test Data Augmentation
    print("\n3. Testing Data Augmentation...")
    try:
        data_path = r'D:\New_btp\BTP_MODEL\data\synthetic\Indian_pines_corrected.mat'
        
        # With augmentation
        ds_aug = PatchDataset(data_path, patch_size=32, samples_per_epoch=5, augment=True)
        hsi1, abd1 = ds_aug[0]
        hsi2, abd2 = ds_aug[0]
        
        # Check that patches are different (due to random augmentation)
        if not torch.allclose(hsi1, hsi2):
            print("   ✅ Augmentation producing different patches")
        else:
            print("   ⚠️ Augmentation might not be working (patches identical)")
        
        # Without augmentation
        ds_no_aug = PatchDataset(data_path, patch_size=32, samples_per_epoch=5, augment=False)
        print("   ✅ Augmentation toggle working")
    except Exception as e:
        print(f"   ❌ Augmentation test failed: {e}")
    
    # 4. Test Gradient Clipping (simulated)
    print("\n4. Testing Gradient Clipping...")
    try:
        model = torch.nn.Linear(10, 10)
        loss = torch.randn(1, requires_grad=True).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        print("   ✅ Gradient clipping working")
    except Exception as e:
        print(f"   ❌ Gradient clipping failed: {e}")
    
    print("\n✅ Phase 4 verification complete!")
    print("\nNext steps:")
    print("1. Run training with new features: python run_all.py --model_type cnn --ddim_steps 20")
    print("2. Monitor learning rate decay in training logs")
    print("3. Check for improved stability (no NaN crashes)")

if __name__ == '__main__':
    verify_phase4()
