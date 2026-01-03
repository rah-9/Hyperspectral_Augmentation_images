import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridSTU(nn.Module):
    """
    Spatial-Spectral Unmixing Network (CNN-based).
    Uses 3D Convs to extract spectral-spatial features, followed by 2D Convs.
    Input: (Batch, Bands, H, W)
    Output: (Batch, R, H, W)
    """
    def __init__(self, B=64, R=3):
        super().__init__()
        self.B = B
        self.R = R
        
        # 3D Conv Layer 1
        # Input: (N, 1, B, H, W) -> Output: (N, 8, B-K+1, H, W)
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(7, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(8),
            nn.ReLU()
        )
        
        # 3D Conv Layer 2
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(16),
            nn.ReLU()
        )
        
        # 3D Conv Layer 3
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU()
        )
        
        # Calculate resulting spectral dimension after valid 3D convs
        # L1: B - 6
        # L2: (B-6) - 4 = B - 10
        # L3: (B-10) - 2 = B - 12
        self.final_bands = B - 12
        if self.final_bands <= 0:
            raise ValueError(f"Number of bands {B} is too small for this 3D CNN depth.")
            
        # Flatten 3D features to 2D
        # (N, 32, final_bands, H, W) -> (N, 32*final_bands, H, W)
        self.flatten_dim = 32 * self.final_bands
        
        # 2D Spatial Processing
        self.conv2d_1 = nn.Sequential(
            nn.Conv2d(self.flatten_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        self.conv2d_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        
        # Final projection to Abundances
        self.final = nn.Conv2d(64, R, kernel_size=1)
        
    def forward(self, x):
        # x: (N, B, H, W)
        # Add channel dim for 3D conv: (N, 1, B, H, W)
        x = x.unsqueeze(1)
        
        x = self.conv3d_1(x)
        x = self.conv3d_2(x)
        x = self.conv3d_3(x)
        
        # Reshape to 2D: (N, C*D, H, W)
        N, C, D, H, W = x.shape
        x = x.reshape(N, C*D, H, W)
        
        x = self.conv2d_1(x)
        x = self.conv2d_2(x)
        
        logits = self.final(x)
        
        # Softmax over R dimension for abundance constraints
        A = F.softmax(logits, dim=1)
        return A
