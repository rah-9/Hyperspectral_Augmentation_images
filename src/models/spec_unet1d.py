# src/models/spec_unet1d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import ResBlock1D, SinusoidalPositionEmbeddings

class ResUNet1D(nn.Module):
    """
    Enhanced 1D UNet for spectral vectors (B,)
    Input shape: (batch, B)
    """
    def __init__(self, B=64, ch=64, channel_mults=(1, 2, 4)):
        super().__init__()
        self.B = B
        self.ch = ch
        
        # Time embedding
        time_dim = ch * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(ch),
            nn.Linear(ch, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.inc = nn.Conv1d(1, ch, 3, padding=1)
        
        # Downsampling
        self.downs = nn.ModuleList([])
        in_ch = ch
        for i, mult in enumerate(channel_mults):
            out_ch = ch * mult
            is_last = i == len(channel_mults) - 1
            
            self.downs.append(nn.ModuleList([
                ResBlock1D(in_ch, out_ch, time_emb_dim=time_dim),
                ResBlock1D(out_ch, out_ch, time_emb_dim=time_dim),
                nn.Conv1d(out_ch, out_ch, 4, 2, 1) if not is_last else nn.Conv1d(out_ch, out_ch, 3, 1, 1)
            ]))
            in_ch = out_ch

        # Middle
        mid_ch = ch * channel_mults[-1]
        self.mid_block1 = ResBlock1D(mid_ch, mid_ch, time_emb_dim=time_dim)
        self.mid_block2 = ResBlock1D(mid_ch, mid_ch, time_emb_dim=time_dim)

        # Upsampling
        self.ups = nn.ModuleList([])
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = ch * mult
            is_last = i == 0
            
            skip_ch = out_ch
            
            self.ups.append(nn.ModuleList([
                ResBlock1D(in_ch + skip_ch, out_ch, time_emb_dim=time_dim),
                ResBlock1D(out_ch, out_ch, time_emb_dim=time_dim),
                nn.ConvTranspose1d(out_ch, out_ch, 4, 2, 1) if not is_last else nn.Conv1d(out_ch, out_ch, 3, 1, 1)
            ]))
            in_ch = out_ch

        self.outc = nn.Conv1d(ch, 1, 3, padding=1)

    def forward(self, x, t):
        # x: (B,) or (batch, B)
        if x.dim()==1:
            x = x.unsqueeze(0)
        b = x.shape[0]
        x = x.unsqueeze(1)  # (b,1,B)
        
        if t.dim() == 2:
            t = t.squeeze(1)
            
        t = self.time_mlp(t)
        
        x = self.inc(x)
        
        skips = []
        for block1, block2, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            skips.append(x)
            x = downsample(x)
            
        x = self.mid_block1(x, t)
        x = self.mid_block2(x, t)
        
        for block1, block2, upsample in self.ups:
            skip = skips.pop()
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='nearest')
                
            x = torch.cat([x, skip], dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = upsample(x)
            
        out = self.outc(x)  # (b,1,B)
        out = out.squeeze(1)
        return out

# Alias for backward compatibility
Tiny1DUNet = ResUNet1D
