"""
U-Net architecture for diffusion model.
"""
import torch
import torch.nn as nn
import math


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResBlock(nn.Module):
    """Residual block with time conditioning"""
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, t_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        
        # Add time embedding
        t = self.time_mlp(t_emb)
        h = h + t[:, :, None, None]
        
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        
        return h + self.shortcut(x)


class SimpleUNet(nn.Module):
    """
    U-Net for 64x64 images with skip connections.
    """
    def __init__(self, img_channels=3, time_dim=128, base_channels=64):
        super().__init__()
        
        self.time_dim = time_dim
        self.time_embed = TimeEmbedding(time_dim)
        
        # Encoder (downsample): 64 -> 32 -> 16 -> 8
        self.enc1 = ResBlock(img_channels, base_channels, time_dim)
        self.enc2 = ResBlock(base_channels, base_channels * 2, time_dim)
        self.enc3 = ResBlock(base_channels * 2, base_channels * 4, time_dim)
        self.enc4 = ResBlock(base_channels * 4, base_channels * 4, time_dim)
        
        self.down1 = nn.Conv2d(base_channels, base_channels, 3, stride=2, padding=1)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 2, 3, stride=2, padding=1)
        self.down3 = nn.Conv2d(base_channels * 4, base_channels * 4, 3, stride=2, padding=1)
        
        # Bottleneck
        self.bottleneck = ResBlock(base_channels * 4, base_channels * 4, time_dim)
        
        # Decoder (upsample): 8 -> 16 -> 32 -> 64
        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 4, 4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1)
        self.up3 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1)
        
        self.dec1 = ResBlock(base_channels * 8, base_channels * 4, time_dim)
        self.dec2 = ResBlock(base_channels * 4, base_channels * 2, time_dim)
        self.dec3 = ResBlock(base_channels * 2, base_channels, time_dim)
        
        # Output
        self.out = nn.Conv2d(base_channels, img_channels, 3, padding=1)
    
    def forward(self, x, t):
        # Time embedding
        t_emb = self.time_embed(t)
        
        # Encoder
        e1 = self.enc1(x, t_emb)  # 64x64
        e1_down = self.down1(e1)   # 32x32
        
        e2 = self.enc2(e1_down, t_emb)  # 32x32
        e2_down = self.down2(e2)         # 16x16
        
        e3 = self.enc3(e2_down, t_emb)  # 16x16
        e3_down = self.down3(e3)         # 8x8
        
        e4 = self.enc4(e3_down, t_emb)  # 8x8
        
        # Bottleneck
        b = self.bottleneck(e4, t_emb)  # 8x8
        
        # Decoder with skip connections
        d1 = self.up1(b)  # 16x16
        d1 = torch.cat([d1, e3], dim=1)
        d1 = self.dec1(d1, t_emb)
        
        d2 = self.up2(d1)  # 32x32
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2, t_emb)
        
        d3 = self.up3(d2)  # 64x64
        d3 = torch.cat([d3, e1], dim=1)
        d3 = self.dec3(d3, t_emb)
        
        out = self.out(d3)
        return out


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test with 64x64 images
    model = SimpleUNet()
    x = torch.randn(2, 3, 64, 64)
    t = torch.randint(0, 1000, (2,))
    out = model(x, t)
    print(f"Input: {x.shape}")
    print(f"Output: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
