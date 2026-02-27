import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from models.cbam_module import CBAM

class EfficientCBAMBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.effnet = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1).features
        # Channel sizes for EfficientNet-B0 (adapt as needed for other versions)
        self.cbam1 = CBAM(24)    # after block 2
        self.cbam2 = CBAM(40)    # after block 4
        self.cbam3 = CBAM(80)    # after block 6
        self.cbam4 = CBAM(112)   # after block 8
        self.cbam5 = CBAM(320)   # after last block

    def forward(self, x):
        x = self.effnet[0:2](x)
        x1 = self.cbam1(x)
        x = self.effnet[2:4](x1)
        x2 = self.cbam2(x)
        x = self.effnet[4:6](x2)
        x3 = self.cbam3(x)
        x = self.effnet[6:8](x3)
        x4 = self.cbam4(x)
        x = self.effnet[8:](x4)
        x5 = self.cbam5(x)
        return [x2, x3, x4, x5]  # multi-scale features for YOLOv8
