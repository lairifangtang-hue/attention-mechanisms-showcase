import torch
import torch.nn as nn
import torch.nn.functional as F

class StyleAttentionModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.f = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.g = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.h = nn.Conv2d(in_channels, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, content_feat, style_feat):
        batch_size, C, H, W = content_feat.size()
        
        # Q from content
        query = self.f(content_feat).view(batch_size, -1, H * W).permute(0, 2, 1)
        # K from style
        key = self.g(style_feat).view(batch_size, -1, H * W)
        
        # Attention map
        energy = torch.bmm(query, key)
        attention = self.softmax(energy)
        
        # V from style
        value = self.h(style_feat).view(batch_size, -1, H * W)
        
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch_size, C, H, W)
        
        return out

class SANet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.sam = StyleAttentionModule(in_channels)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

    def forward(self, content_feat, style_feat):
        out = self.sam(content_feat, style_feat)
        return self.conv(out + content_feat)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 256, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 128, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 64, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 3, (3, 3)),
        )

    def forward(self, x):
        return self.decoder(x)
