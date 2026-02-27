import torch
import torch.nn as nn
import torch.nn.functional as F
from models.cbam_module import CBAM

class LightBiFPN(nn.Module):
    # Matches Backbone outputs: [x1, x2, x3, x4, x5]
    # x1=Stride 2, x2=Stride 4, ... x5=Stride 32
    def __init__(self, channels_list=[16, 24, 40, 112, 160]):
        super().__init__()
        self.act = nn.SiLU()

        # 1x1 Convs to align all input channels to 64
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(c, 64, 1, bias=False) for c in channels_list
        ])

        # 3x3 Convs for fusion
        self.fuse_convs = nn.ModuleList([
            nn.Conv2d(64, 64, 3, padding=1, bias=False) for _ in range(5)
        ])

        # Attention blocks for each scale
        self.cbam_blocks = nn.ModuleList([CBAM(64) for _ in range(5)])

    def forward(self, features):
        # [x1, x2, x3, x4, x5] from Backbone
        projections = [self.act(conv(f)) for conv, f in zip(self.smooth_convs, features)]
        x1, x2, x3, x4, x5 = projections

        # --- Top-Down Pathway ---
        
        # P5 (Stride 32) -> Fused but NOT returned (too coarse for tiny objects)
        p5_in = x5
        p5_out = self.cbam_blocks[4](self.fuse_convs[4](p5_in))

        # P4 (Stride 16)
        p4_in = x4 + F.interpolate(p5_out, scale_factor=2, mode='nearest')
        p4_out = self.cbam_blocks[3](self.fuse_convs[3](p4_in))

        # P3 (Stride 8)
        p3_in = x3 + F.interpolate(p4_out, scale_factor=2, mode='nearest')
        p3_out = self.cbam_blocks[2](self.fuse_convs[2](p3_in))

        # P2 (Stride 4) - CRITICAL FOR TINY OBJECTS
        p2_in = x2 + F.interpolate(p3_out, scale_factor=2, mode='nearest')
        p2_out = self.cbam_blocks[1](self.fuse_convs[1](p2_in))

        # We stop at P2. P1 (Stride 2) is too memory intensive for 4GB VRAM.
        
        # Return [P2, P3, P4] (Strides 4, 8, 16)
        return [p2_out, p3_out, p4_out]