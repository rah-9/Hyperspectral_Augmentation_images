# src/train_stu.py
import torch, numpy as np
from torch import nn, optim
from src.models.stu import TinySTU
from src.utils import load_synthetic
import os

import argparse
from src.models.stu_cnn import HybridSTU
from src.patch_loader import PatchDataset
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

def train_stu(epochs=20, lr=1e-3, device='cuda', data_path='data/synthetic', model_type='mlp', samples_per_epoch=1000):
    print(f"Training STU with model_type={model_type}...")
    
    if model_type == 'cnn':
        # CNN Training with PatchDataset
        # 1. Setup Data
        ds = PatchDataset(data_path, patch_size=32, samples_per_epoch=samples_per_epoch)
        dl = DataLoader(ds, batch_size=16, shuffle=True)
        
        # 2. Setup Model
        # Get B from dataset
        sample_hsi, _ = ds[0]
        B = sample_hsi.shape[0]
        R = ds.R
        
        model = HybridSTU(B=B, R=R).to(device)
        opt = optim.Adam(model.parameters(), lr=lr)
        scheduler = CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.MSELoss()
        
        # Tensorboard
        writer = SummaryWriter('runs/stu_cnn')
        
        # 3. Training Loop
        for ep in range(epochs):
            total_loss = 0.0
            steps = 0
            for hsi, abd in dl:
                hsi = hsi.to(device)
                abd = abd.to(device)
                
                pred = model(hsi)
                loss = loss_fn(pred, abd)
                
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                
                total_loss += loss.item()
                steps += 1
            
            scheduler.step()
            avg_loss = total_loss/steps
            writer.add_scalar('Loss/train', avg_loss, ep)
            writer.add_scalar('LR', scheduler.get_last_lr()[0], ep)
            print(f"[STU-CNN] Epoch {ep+1}/{epochs} loss {avg_loss:.6f}, lr={scheduler.get_last_lr()[0]:.6f}")
            
        save_name = 'checkpoints/stu_cnn.pth'
        torch.save(model.state_dict(), save_name)
        print(f"Saved STU-CNN checkpoint to {save_name}")
        writer.close()
        return model

    else:
        # Legacy MLP Training
        hsis, abds, E = load_synthetic(data_path)
        # flatten pixels: dataset pixels x B
        N, H, W, B = hsis.shape
        R = abds.shape[-1]
        X = hsis.reshape(-1, B).astype('float32')
        A_gt = abds.reshape(-1, R).astype('float32')
        model = TinySTU(B=B, R=R)
        model.to(device)
        opt = optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        X_t = torch.from_numpy(X).to(device)
        A_t = torch.from_numpy(A_gt).to(device)
        batch = 1024
        for ep in range(epochs):
            perm = torch.randperm(X_t.shape[0])
            total = 0.0
            for i in range(0, X_t.shape[0], batch):
                idx = perm[i:i+batch]
                xb = X_t[idx]
                ab = A_t[idx]
                pred = model(xb)
                loss = loss_fn(pred, ab)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                total += loss.item()*xb.shape[0]
            scheduler.step()
            avg_loss = total/X_t.shape[0]
            writer.add_scalar('Loss/train', avg_loss, ep)
            writer.add_scalar('LR', scheduler.get_last_lr()[0], ep)
            print(f"[STU-MLP] Epoch {ep+1}/{epochs} loss {avg_loss:.6f}, lr={scheduler.get_last_lr()[0]:.6f}")
        os.makedirs('checkpoints', exist_ok=True)
        torch.save({'model': model.state_dict(), 'E': E}, 'checkpoints/stu.pth')
        print("Saved STU checkpoint.")
        writer.close()
        return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    train_stu(epochs=args.epochs, model_type=args.model_type)
