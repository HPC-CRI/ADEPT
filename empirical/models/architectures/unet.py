import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class DoubleConv(nn.Module):
    """(Conv => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # in_channels is the total number of channels after concatenation
        # out_channels is the desired number of output channels
        
        # if bilinear, use normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # in_channels is after concatenation, so we need half of that for the first conv input
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # For transposed conv, we're upsampling the higher-level feature map
            # which is half of the total channels after concatenation
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # x1 is the higher-level feature map that needs to be upsampled
        # x2 is the skip connection from the encoder
        
        x1 = self.up(x1)
        
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate along the channel dimension
        x = torch.cat([x2, x1], dim=1)
        
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, backbone_name='resnet50', num_classes=2, pretrained_backbone=None, bilinear=True):
        super(UNet, self).__init__()
        self.n_classes = num_classes
        self.bilinear = bilinear

        # Use ResNet as the encoder backbone
        if backbone_name == 'resnet50':
            backbone = models.resnet50(weights=pretrained_backbone)
            self.in_channels = 3
            # Correct channel sizes for ResNet50
            self.inc = 64  # Initial conv layer output
            self.enc1 = 256  # Layer 1 output
            self.enc2 = 512  # Layer 2 output
            self.enc3 = 1024  # Layer 3 output
            self.enc4 = 2048  # Layer 4 output
        elif backbone_name == 'resnet34' or backbone_name == 'resnet18':
            backbone = models.resnet34(weights=pretrained_backbone) if backbone_name == 'resnet34' else models.resnet18(weights=pretrained_backbone)
            self.in_channels = 3
            # Correct channel sizes for ResNet34/18
            self.inc = 64
            self.enc1 = 64
            self.enc2 = 128
            self.enc3 = 256
            self.enc4 = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Extract encoder layers from ResNet
        self.firstconv = backbone.conv1
        self.firstbn = backbone.bn1
        self.firstrelu = backbone.relu
        self.firstmaxpool = backbone.maxpool
        self.encoder1 = backbone.layer1
        self.encoder2 = backbone.layer2
        self.encoder3 = backbone.layer3
        self.encoder4 = backbone.layer4

        # Decoder path - make sure the channel sizes match after concatenation
        factor = 2 if bilinear else 1
        
        # Calculate decoder channel sizes carefully
        # After concatenation, the input to each Up module will be:
        # up1: enc4 + enc3 = 2048 + 1024 = 3072 channels (for ResNet50)
        # up2: (enc3//factor) + enc2 = 512 + 512 = 1024 channels (for ResNet50)
        # up3: (enc2//factor) + enc1 = 256 + 256 = 512 channels (for ResNet50)
        # up4: (enc1//factor) + inc = 128 + 64 = 192 channels (for ResNet50)
        
        self.up1 = Up(self.enc4 + self.enc3, self.enc3 // factor, bilinear)
        self.up2 = Up(self.enc3 // factor + self.enc2, self.enc2 // factor, bilinear)
        self.up3 = Up(self.enc2 // factor + self.enc1, self.enc1 // factor, bilinear)
        self.up4 = Up(self.enc1 // factor + self.inc, self.inc, bilinear)
        self.outc = OutConv(self.inc, num_classes)

    def forward(self, x):
        # Encoder path
        x0 = self.firstconv(x)  # Initial conv
        x0 = self.firstbn(x0)
        x0 = self.firstrelu(x0)
        
        x1 = self.firstmaxpool(x0)
        x1 = self.encoder1(x1)  # enc1
        
        x2 = self.encoder2(x1)  # enc2
        x3 = self.encoder3(x2)  # enc3
        x4 = self.encoder4(x3)  # enc4
        
        # # Print feature map shapes for debugging
        # if torch.distributed.get_rank() == 0 and torch.distributed.is_initialized():
        #     print(f"Feature map shapes: x0={x0.shape}, x1={x1.shape}, x2={x2.shape}, x3={x3.shape}, x4={x4.shape}")
        
        # Decoder path
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        logits = self.outc(x)

        if logits.shape[-2:] != (256, 256):  # Adjust dimensions based on your input size
            logits = F.interpolate(logits, size=(256, 256), mode='bilinear', align_corners=True)
        
        # To match torchvision's segmentation model interface
        return {"out": logits}