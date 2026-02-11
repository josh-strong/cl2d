import torch
import torch.nn as nn
from torchvision import models


class ResNet18Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            m.conv1,
            m.bn1,
            m.relu,
            m.maxpool,
            m.layer1,
            m.layer2,
            m.layer3,
            m.layer4,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 512

    def forward(self, x):
        f = self.stem(x)
        return self.pool(f).flatten(1)


class MultiLabelL2D_Hierarchical(nn.Module):
    def __init__(self, num_labels, backbone, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.backbone = backbone
        self.img_proj = nn.Sequential(
            nn.Linear(backbone.out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 3) for _ in range(num_labels)])

    def forward(self, x):
        h = self.backbone(x)
        z = self.img_proj(h)
        return torch.stack([head(z) for head in self.heads], dim=1)
