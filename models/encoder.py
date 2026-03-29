"""ResNet50 encoder for multi-scale feature extraction."""
import torch
from torch import nn
from torchvision import models


class Encoder(nn.Module):
    """Wraps a ResNet backbone to extract features at multiple scales."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> dict:
        conv1 = self.base.conv1(x)
        layer1 = self.base.layer1(self.base.maxpool(self.base.relu(self.base.bn1(conv1))))
        layer2 = self.base.layer2(layer1)
        layer3 = self.base.layer3(layer2)
        layer4 = self.base.layer4(layer3)
        features = self.base.fc(self.base.avgpool(layer4).flatten(start_dim=1))

        return {
            'conv1': conv1,
            'layer1': layer1,
            'layer2': layer2,
            'layer3': layer3,
            'layer4': layer4,
            'features': features
        }


def create_encoder(encoder_type: str = "resnet50", pretrained: bool = True,
                   device: str = "cuda:0") -> Encoder:
    """Create an encoder from a pretrained ResNet backbone."""
    if encoder_type != "resnet50":
        raise ValueError(f"Unsupported encoder type: {encoder_type}")

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    base = models.resnet50(weights=weights)
    base.fc = nn.Linear(2048, 2048)

    return Encoder(base).to(device)