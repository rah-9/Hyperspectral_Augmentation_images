# src/train_abunddm.py
import torch, numpy as np, os
from src.models.abund_unet2d import Tiny2DUNet
from src.diffusion.ddpm import SimpleDDPM
from src.utils import load_synthetic
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from src.patch_loader import PatchDataset

def train_abunddm(epochs=200, lr=2e-4, device='cuda', data_path='data/synthetic', patch_size=32, samples_per_epoch=1000):
    """
    Train AbundDM with patch-based training for memory efficiency.
    Uses 32x32 patches and batch_size=4 to fit on 4GB GPUs.
    """
    # Use PatchDataset for scalable training (small patches for memory efficiency)
    dataset = PatchDataset(data_path, patch_size=patch_size, samples_per_epoch=samples_per_epoch, augment=True)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    # Get R from dataset sample
    _, sample_abd = dataset[0]
    R = sample_abd.shape[0]
    
    model = Tiny2DUNet(R=R, ch=32).to(device)
    ddpm = SimpleDDPM(model, T=50, device=device)
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(opt, T_max=epochs)
    writer = SummaryWriter('runs/abunddm')
    
    print(f"[AbundDM] Starting training with {len(dataloader)} batches per epoch...")
    for ep in range(epochs):
        total = 0.0
        steps = 0
        for _, xb in dataloader:  # xb is abundance patch (B, R, P, P)
            xb = xb.to(device)
            t = torch.randint(0, ddpm.T, (xb.shape[0],), device=device)
            noise = torch.randn_like(xb)
            x_t = ddpm.q_sample(xb, t, noise=noise)
            pred = model(x_t, t.float().unsqueeze(1))
            loss = ((pred - noise)**2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item()
            steps += 1
        scheduler.step()
        avg_loss = total / steps
        writer.add_scalar('Loss/train', avg_loss, ep)
        writer.add_scalar('LR', scheduler.get_last_lr()[0], ep)
        if (ep+1) % 10 == 0:
            print(f"[AbundDM] Ep {ep+1}/{epochs} loss {avg_loss:.6f}, lr={scheduler.get_last_lr()[0]:.6f}")
    
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/abunddm.pth')
    print("Saved AbundDM checkpoint.")
    writer.close()

if __name__ == '__main__':
    train_abunddm()
