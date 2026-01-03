# src/models/abund_unet2d.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import ResBlock, AttentionBlock, SinusoidalPositionEmbeddings

class ResUNet2D(nn.Module):
    """
    Enhanced 2D UNet with Residual Blocks and Attention.
    """
    def __init__(self, R=3, ch=64, channel_mults=(1, 2, 4)):
        super().__init__()
        self.R = R
        self.ch = ch
        
        # Time embedding
        time_dim = ch * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(ch),
            nn.Linear(ch, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.inc = nn.Conv2d(R, ch, 3, padding=1)
        
        # Downsampling
        self.downs = nn.ModuleList([])
        in_ch = ch
        for i, mult in enumerate(channel_mults):
            out_ch = ch * mult
            is_last = i == len(channel_mults) - 1
            
            self.downs.append(nn.ModuleList([
                ResBlock(in_ch, out_ch, time_emb_dim=time_dim),
                ResBlock(out_ch, out_ch, time_emb_dim=time_dim),
                AttentionBlock(out_ch) if i >= 1 else nn.Identity(), # Attention at lower resolutions
                nn.Conv2d(out_ch, out_ch, 4, 2, 1) if not is_last else nn.Conv2d(out_ch, out_ch, 3, 1, 1)
            ]))
            in_ch = out_ch

        # Middle
        mid_ch = ch * channel_mults[-1]
        self.mid_block1 = ResBlock(mid_ch, mid_ch, time_emb_dim=time_dim)
        self.mid_attn = AttentionBlock(mid_ch)
        self.mid_block2 = ResBlock(mid_ch, mid_ch, time_emb_dim=time_dim)

        # Upsampling
        self.ups = nn.ModuleList([])
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = ch * mult
            is_last = i == 0
            
            # For each down level, we have 2 resblocks + attn + downsample/conv
            # So we need to concatenate skip connections.
            # In UNet, usually we concat and then reduce channels.
            # Here we simplify: input to up is (current + skip) -> ResBlock
            
            # We need to match the channel counts carefully.
            # The skip connection comes from the output of the second ResBlock in the corresponding down layer.
            skip_ch = out_ch
            
            self.ups.append(nn.ModuleList([
                ResBlock(in_ch + skip_ch, out_ch, time_emb_dim=time_dim),
                ResBlock(out_ch, out_ch, time_emb_dim=time_dim),
                AttentionBlock(out_ch) if i >= 1 else nn.Identity(),
                nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1) if not is_last else nn.Conv2d(out_ch, out_ch, 3, 1, 1)
            ]))
            in_ch = out_ch

        self.outc = nn.Conv2d(ch, R, 3, padding=1)

    def forward(self, x, t):
        # x: (b, R, H, W)
        if t.dim() == 2:
            t = t.squeeze(1)
            
        t = self.time_mlp(t)
        
        x = self.inc(x)
        
        skips = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            skips.append(x)
            x = downsample(x)
            
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        
        for block1, block2, attn, upsample in self.ups:
            skip = skips.pop()
            # Handle potential shape mismatch due to odd dimensions
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='nearest')
                
            x = torch.cat([x, skip], dim=1)
            x = block1(x, t)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)
            
        return self.outc(x)

# Alias for backward compatibility if needed, though we prefer using the new name
Tiny2DUNet = ResUNet2D
