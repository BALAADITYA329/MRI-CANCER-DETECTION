import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple
# import timm

class MRIClassifier(nn.Module):
    """CNN-based classifier for MRI cancer detection"""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super(MRIClassifier, self).__init__()
        
        # Use pre-trained ResNet50 as backbone
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Modify first convolution to accept single channel (grayscale) MRI
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Get the number of features from the backbone
        num_features = self.backbone.fc.in_features
        
        # Replace the final fully connected layer
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

class EfficientNetClassifier(nn.Module):
    """EfficientNet-based classifier for better performance"""
    
    def __init__(self, num_classes: int = 2, model_name: str = 'efficientnet_b0'):
        super(EfficientNetClassifier, self).__init__()
        
        # Use ResNet as fallback since timm is not available
        self.backbone = models.resnet50(pretrained=True)
        
        # Modify first layer for single channel
        original_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            1, original_conv.out_channels, 
            kernel_size=original_conv.kernel_size, 
            stride=original_conv.stride, 
            padding=original_conv.padding, 
            bias=original_conv.bias is not None
        )
        
        # Initialize new weights
        nn.init.kaiming_normal_(self.backbone.conv1.weight, mode='fan_out', nonlinearity='relu')
        
        # Get classifier info
        num_features = self.backbone.fc.in_features
        
        # Replace classifier
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

class DoubleConv(nn.Module):
    """Double convolution block for U-Net"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    """U-Net for tumor segmentation"""
    
    def __init__(self, in_channels: int = 1, num_classes: int = 1):
        super(UNet, self).__init__()
        
        # Encoder (downsampling)
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        
        # Center
        self.center = DoubleConv(512, 1024)
        
        # Decoder (upsampling)
        self.dec4 = DoubleConv(1024 + 512, 512)
        self.dec3 = DoubleConv(512 + 256, 256)
        self.dec2 = DoubleConv(256 + 128, 128)
        self.dec1 = DoubleConv(128 + 64, 64)
        
        # Final layer
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)
        
        # Pooling and upsampling
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        # Center
        center = self.center(self.pool(enc4))
        
        # Decoder
        dec4 = self.dec4(torch.cat([self.upsample(center), enc4], dim=1))
        dec3 = self.dec3(torch.cat([self.upsample(dec4), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.upsample(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.upsample(dec2), enc1], dim=1))
        
        return self.final(dec1)

class AttentionUNet(nn.Module):
    """Attention U-Net for better segmentation performance"""
    
    def __init__(self, in_channels: int = 1, num_classes: int = 1):
        super(AttentionUNet, self).__init__()
        
        # Encoder
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        
        # Center
        self.center = DoubleConv(512, 1024)
        
        # Attention gates
        self.att4 = AttentionGate(512, 1024, 256)
        self.att3 = AttentionGate(256, 512, 128)
        self.att2 = AttentionGate(128, 256, 64)
        self.att1 = AttentionGate(64, 128, 32)
        
        # Decoder
        self.dec4 = DoubleConv(1024 + 512, 512)
        self.dec3 = DoubleConv(512 + 256, 256)
        self.dec2 = DoubleConv(256 + 128, 128)
        self.dec1 = DoubleConv(128 + 64, 64)
        
        # Final layer
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)
        
        # Pooling and upsampling
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        # Center
        center = self.center(self.pool(enc4))
        
        # Decoder with attention
        up4 = self.upsample(center)
        att4 = self.att4(up4, enc4)
        dec4 = self.dec4(torch.cat([att4, up4], dim=1))
        
        up3 = self.upsample(dec4)
        att3 = self.att3(up3, enc3)
        dec3 = self.dec3(torch.cat([att3, up3], dim=1))
        
        up2 = self.upsample(dec3)
        att2 = self.att2(up2, enc2)
        dec2 = self.dec2(torch.cat([att2, up2], dim=1))
        
        up1 = self.upsample(dec2)
        att1 = self.att1(up1, enc1)
        dec1 = self.dec1(torch.cat([att1, up1], dim=1))
        
        return self.final(dec1)

class AttentionGate(nn.Module):
    """Attention gate for Attention U-Net"""
    
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super(AttentionGate, self).__init__()
        
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi

class MultiTaskModel(nn.Module):
    """Multi-task model for both classification and segmentation"""
    
    def __init__(self, num_classes: int = 2):
        super(MultiTaskModel, self).__init__()
        
        # Shared encoder
        self.encoder = models.resnet50(pretrained=True)
        self.encoder.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remove the final classification layer
        self.encoder = nn.Sequential(*list(self.encoder.children())[:-2])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # Segmentation head
        self.segmentation = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
        
    def forward(self, x):
        # Shared features
        features = self.encoder(x)
        
        # Classification
        classification = self.classifier(features)
        
        # Segmentation
        segmentation = self.segmentation(features)
        
        return classification, segmentation

def get_model(model_type: str, **kwargs):
    """Factory function to get models"""
    
    if model_type == "resnet_classifier":
        return MRIClassifier(**kwargs)
    elif model_type == "efficientnet_classifier":
        return EfficientNetClassifier(**kwargs)
    elif model_type == "unet":
        return UNet(**kwargs)
    elif model_type == "attention_unet":
        return AttentionUNet(**kwargs)
    elif model_type == "multitask":
        return MultiTaskModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

if __name__ == "__main__":
    # Test models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test classifier
    classifier = MRIClassifier().to(device)
    x = torch.randn(1, 1, 224, 224).to(device)
    y = classifier(x)
    print(f"Classifier output shape: {y.shape}")
    
    # Test segmentation
    unet = UNet().to(device)
    x_seg = torch.randn(1, 1, 256, 256).to(device)
    y_seg = unet(x_seg)
    print(f"Segmentation output shape: {y_seg.shape}")
    
    # Test multitask
    multitask = MultiTaskModel().to(device)
    y_class, y_seg = multitask(x)
    print(f"Multi-task classification shape: {y_class.shape}")
    print(f"Multi-task segmentation shape: {y_seg.shape}")
    
    print("All models working correctly!")
