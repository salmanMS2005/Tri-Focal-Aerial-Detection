import torch
import torch.nn as nn
import math

# DFL (Distribution Focal Loss) helper - Mandatory for YOLOv8
class DFL(nn.Module):
    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1
    def forward(self, x):
        b, c, a = x.shape
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)

class TinyMultiScaleHead(nn.Module):
    def __init__(self, num_classes=5, in_channels=[64, 64, 64, 64]):
        super().__init__()
        self.nc = num_classes  
        self.nl = 4            # P1, P2, P3, P4
        self.reg_max = 16      # Standard DFL channels
        self.no = num_classes + self.reg_max * 4 
        self.stride = torch.tensor([2., 4., 8., 16.]) # Define strides explicitly

        self.cv2 = nn.ModuleList() # Box Branch
        self.cv3 = nn.ModuleList() # Class Branch
        self.dfl = DFL(self.reg_max)

        for x in in_channels:
            # Box Branch
            self.cv2.append(nn.Sequential(
                nn.Conv2d(x, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 4 * self.reg_max, 1)
            ))
            # Class Branch
            self.cv3.append(nn.Sequential(
                nn.Conv2d(x, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, num_classes, 1)
            ))

    def forward(self, x):
        # x is list of [P1, P2, P3, P4] features
        # We process them and output the concatenated tensor needed by v8Loss
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        
        if self.training:
            return x
        
        # Note: Inference decoding is usually handled by the Ultralytics wrapper
        # returning 'x' here allows the trainer to calculate loss correctly.
        return x