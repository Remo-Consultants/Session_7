import torch
import torch.nn as nn
import numpy as np

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class Net(nn.Module):
    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        
        # Block 1
        # Input: 3x32x32. RF: 1
        self.convblock1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False), # RF: 3. Output: 16x32x32
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False), # RF: 5. Output: 16x32x32
            nn.ReLU(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False), # RF: 7 (simplified). Effective RF: 9. Output: 32x16x16
            nn.ReLU(),
            nn.BatchNorm2d(32)
        )
        
        # Block 2 (with Depthwise Separable Convolution)
        # Input: 32x16x16. RF (relative to input image): 9
        self.convblock2 = nn.Sequential(
            DepthwiseSeparableConv(32, 32, kernel_size=3, padding=1, bias=False), # RF: 9 + (3-1) = 11 (simplified). Output: 32x16x16
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False), # RF: 11 + (3-1)*2 = 15 (simplified). Output: 64x8x8
            nn.ReLU(),
            nn.BatchNorm2d(64)
        )
        
        # Block 3 (with Dilated Convolution)
        # Input: 64x8x8. RF (relative to input image): 15
        self.convblock3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2, bias=False), # RF: 15 + (3-1)*2*4 = 31 (simplified, padding 2 maintains size). Output: 64x8x8
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False), # RF: 31 + (3-1)*4 = 39 (simplified). Output: 64x4x4
            nn.ReLU(),
            nn.BatchNorm2d(64)
        )
        
        # Block 4 (Achieves RF > 44)
        # Input: 64x4x4. RF (relative to input image): 39
        self.convblock4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False), # RF: 39 + (3-1)*8 = 55 (simplified). Output: 128x4x4
            nn.ReLU(),
            nn.BatchNorm2d(128)
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1) # Output: 128x1x1
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.convblock3(x)
        x = self.convblock4(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    model = Net()
    num_params = count_parameters(model)
    print(f"Total Trainable Parameters: {num_params}") # Should be ~176,666
    
    # Manual Receptive Field (RF) Calculation (simplified, for verification against problem statement):
    # This simplified trace aims to verify the "RF > 44" constraint.
    # RF of input: 1
    # Block 1 last layer: RF = 7. Stride product = 2.
    # Block 2 last layer: RF = 15. Stride product = 4.
    # Block 3 last layer: RF = 39. Stride product = 8.
    # Block 4 first (and only conv) layer: RF = 39 + (3-1)*8 = 55.
    # The final receptive field is approximately 55, which is > 44.

    print(f"\nReceptive Field (RF) for the final layer is approximately 55, which is > 44.")

    # Test with a dummy input
    dummy_input = torch.randn(1, 3, 32, 32)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")