import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
import os

from src.utils import load_synthetic

class PatchDataset(Dataset):
    def __init__(self, data_path, patch_size=64, samples_per_epoch=1000, mode='train', augment=True):
        """
        Args:
            data_path: Path to directory containing npy files OR path to a .mat file
            patch_size: Spatial size of patches (P, P)
            samples_per_epoch: Number of random patches to draw per epoch (virtual length)
            mode: 'train' or 'val' (currently just affects mmap mode safety)
            augment: Whether to apply data augmentation (flips, rotations)
        """
        super().__init__()
        self.data_path = str(data_path)
        self.patch_size = patch_size
        self.samples_per_epoch = samples_per_epoch
        self.augment = augment and (mode == 'train')  # Only augment during training
        
        # Logic:
        # 1. If data_path is a .mat file, load it into memory (using load_synthetic).
        # 2. If data_path is a directory:
        #    a. If hsis.npy exists, load with mmap (scalable).
        #    b. Else, try to load via load_synthetic (e.g. .mat inside).
        
        self.use_mmap = False
        
        if os.path.isfile(self.data_path) and self.data_path.endswith('.mat'):
            print(f"PatchDataset: Loading .mat file {self.data_path} into memory...")
            self.hsis, self.abds, _ = load_synthetic(self.data_path)
        elif os.path.isdir(self.data_path):
            npy_path = os.path.join(self.data_path, 'hsis.npy')
            if os.path.exists(npy_path):
                print(f"PatchDataset: Found .npy files in {self.data_path}, using mmap...")
                self.hsis = np.load(os.path.join(self.data_path, 'hsis.npy'), mmap_mode='r')
                self.abds = np.load(os.path.join(self.data_path, 'abundances.npy'), mmap_mode='r')
                self.use_mmap = True
            else:
                print(f"PatchDataset: No .npy found in {self.data_path}, trying load_synthetic...")
                self.hsis, self.abds, _ = load_synthetic(self.data_path)
        else:
             # Fallback or error
             print(f"PatchDataset: {self.data_path} not found or invalid. Trying load_synthetic anyway.")
             self.hsis, self.abds, _ = load_synthetic(self.data_path)

        self.N, self.H, self.W, self.B = self.hsis.shape
        self.R = self.abds.shape[-1]
        
        print(f"PatchDataset: Loaded data. Shape: {self.hsis.shape}")
        
    def __len__(self):
        return self.samples_per_epoch
    
    def __getitem__(self, idx):
        # Randomly sample an image index
        n = np.random.randint(0, self.N)
        
        # Randomly sample top-left corner
        # Ensure we don't go out of bounds
        h_start = np.random.randint(0, self.H - self.patch_size + 1)
        w_start = np.random.randint(0, self.W - self.patch_size + 1)
        
        h_end = h_start + self.patch_size
        w_end = w_start + self.patch_size
        
        # Read patch from mmap array
        # (P, P, B)
        hsi_patch = self.hsis[n, h_start:h_end, w_start:w_end, :].astype(np.float32)
        # (P, P, R)
        abd_patch = self.abds[n, h_start:h_end, w_start:w_end, :].astype(np.float32)
        
        # Data augmentation
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                hsi_patch = np.flip(hsi_patch, axis=1).copy()
                abd_patch = np.flip(abd_patch, axis=1).copy()
            
            # Random vertical flip
            if np.random.rand() > 0.5:
                hsi_patch = np.flip(hsi_patch, axis=0).copy()
                abd_patch = np.flip(abd_patch, axis=0).copy()
            
            # Random 90-degree rotation
            k = np.random.randint(0, 4)
            hsi_patch = np.rot90(hsi_patch, k, axes=(0, 1)).copy()
            abd_patch = np.rot90(abd_patch, k, axes=(0, 1)).copy()
        
        # Convert to torch tensors and permute to (C, H, W)
        # HSI: (B, P, P)
        hsi_tensor = torch.from_numpy(hsi_patch).permute(2, 0, 1)
        # Abd: (R, P, P)
        abd_tensor = torch.from_numpy(abd_patch).permute(2, 0, 1)
        
        return hsi_tensor, abd_tensor
