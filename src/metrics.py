import torch
import numpy as np
import torch.nn.functional as F

def psnr(pred, target, max_val=1.0):
    """
    Peak Signal-to-Noise Ratio.
    Higher is better (typically 20-40 dB for good reconstruction).
    """
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(max_val / torch.sqrt(mse))

def ssim(pred, target, window_size=11, size_average=True):
    """
    Structural Similarity Index.
    Range: [-1, 1], higher is better (1 = perfect match).
    Simplified version for 2D images.
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    mu1 = F.avg_pool2d(pred, window_size, stride=1, padding=window_size//2)
    mu2 = F.avg_pool2d(target, window_size, stride=1, padding=window_size//2)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = F.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size//2) - mu1_sq
    sigma2_sq = F.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size//2) - mu2_sq
    sigma12 = F.avg_pool2d(pred * target, window_size, stride=1, padding=window_size//2) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def spectral_angle_mapper(pred, target):
    """
    Spectral Angle Mapper (SAM) metric.
    Measures angle between spectral vectors.
    Lower is better (0 = perfect match, in radians).
    """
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

def rmse(pred, target):
    """
    Root Mean Square Error.
    Lower is better.
    """
    return torch.sqrt(torch.mean((pred - target) ** 2))

def mae(pred, target):
    """
    Mean Absolute Error.
    Lower is better.
    """
    return torch.mean(torch.abs(pred - target))

def compute_all_metrics(pred, target, max_val=1.0):
    """
    Compute all metrics at once.
    Returns a dictionary of metric values.
    """
    metrics = {}
    
    # Convert to torch if numpy
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred).float()
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target).float()
    
    # Ensure same device
    if pred.device != target.device:
        target = target.to(pred.device)
    
    # Basic metrics
    metrics['mse'] = F.mse_loss(pred, target).item()
    metrics['rmse'] = rmse(pred, target).item()
    metrics['mae'] = mae(pred, target).item()
    metrics['psnr'] = psnr(pred, target, max_val).item()
    
    # SSIM for 2D images (B, C, H, W)
    if pred.dim() == 4 and pred.shape[2] > 11 and pred.shape[3] > 11:
        metrics['ssim'] = ssim(pred, target).item()
    
    # SAM for spectral data
    # Flatten spatial dimensions if needed
    if pred.dim() > 2:
        pred_flat = pred.reshape(-1, pred.shape[-1] if pred.dim() == 3 else pred.shape[1])
        target_flat = target.reshape(-1, target.shape[-1] if target.dim() == 3 else target.shape[1])
        metrics['sam'] = spectral_angle_mapper(pred_flat, target_flat).item()
    else:
        metrics['sam'] = spectral_angle_mapper(pred, target).item()
    
    return metrics
