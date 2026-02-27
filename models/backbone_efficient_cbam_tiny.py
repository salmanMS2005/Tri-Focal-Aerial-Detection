import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from models.cbam_module import CBAM

class EfficientCBAMTinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.effnet = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).features

        self.cbam1 = CBAM(16)
        self.cbam2 = CBAM(24)
        self.cbam3 = CBAM(40)
        self.cbam4 = CBAM(112)
        self.cbam5 = CBAM(320)

        self.reduce = nn.Conv2d(320, 160, 1, bias=False)

    def forward(self, x):
        def cp_block(block, x):
            return checkpoint.checkpoint(block, x)

        x = self.effnet[0:2](x)
        x1 = cp_block(self.cbam1, x)
        x = self.effnet[2:3](x1)
        x2 = cp_block(self.cbam2, x)
        x = self.effnet[3:4](x2)
        x3 = cp_block(self.cbam3, x)
        x = self.effnet[4:6](x3)
        x4 = cp_block(self.cbam4, x)
        x = self.effnet[6:](x4)
        x5 = cp_block(self.cbam5, x)
        x5 = self.reduce(x5)
        return [x1, x2, x3, x4, x5]
