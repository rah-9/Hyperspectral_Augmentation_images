import torch
import torch.nn as nn
import torch.nn.functional as F

class SAMLoss(nn.Module):
    """
    Spectral Angle Mapper (SAM) Loss.
    Measures the angle between two spectral vectors.
    Lower angle = more similar spectra.
    """
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target):
        # Normalize to unit vectors
        pred_norm = F.normalize(pred, p=2, dim=-1)
        target_norm = F.normalize(target, p=2, dim=-1)
        
        # Compute cosine similarity
        cos_sim = (pred_norm * target_norm).sum(dim=-1)
        
        # Clamp to avoid numerical issues
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
        
        # Angle in radians
        angle = torch.acos(cos_sim)
        
        # Mean angle
        return angle.mean()

class CombinedLoss(nn.Module):
    """
    Combination of MSE and SAM loss.
    Useful for training on spectral data where both magnitude and angle matter.
    """
    def __init__(self, mse_weight=0.7, sam_weight=0.3):
        super().__init__()
        self.mse_weight = mse_weight
        self.sam_weight = sam_weight
        self.mse = nn.MSELoss()
        self.sam = SAMLoss()
    
    def forward(self, pred, target):
        mse_loss = self.mse(pred, target)
        sam_loss = self.sam(pred, target)
        return self.mse_weight * mse_loss + self.sam_weight * sam_loss
