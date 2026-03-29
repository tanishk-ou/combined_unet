"""Video classifier using the pretrained low-light encoder for action recognition.

The encoder is pretrained via multi-task learning on synthetically darkened COCO
images (image enhancement + semantic segmentation). This module wraps that encoder
in a video classification pipeline with temporal aggregation for evaluating on
video action recognition benchmarks such as ELLAR.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ResNetVideoClassifier(nn.Module):
    """Video action classifier built on the pretrained low-light ResNet50 encoder.

    Architecture:
        1. ResNet50 backbone (from multi-task UNet encoder) extracts per-frame
           spatial features: (B*T, 3, 224, 224) → (B*T, 2048)
        2. Temporal aggregation pools T frame features into a single clip
           representation: (B, T, 2048) → (B, 2048)
        3. Classification head maps to action classes: (B, 2048) → (B, num_classes)

    Args:
        num_classes: Number of action classes (default: 12 for ELLAR).
        head_type: Classification head type — ``'linear'`` or ``'mlp'``.
        hidden_dim: Hidden dimension for the MLP head (ignored if ``head_type='linear'``).
        aggregation: Temporal aggregation method — ``'mean'``, ``'max'``, or ``'attention'``.
    """

    def __init__(
        self,
        num_classes: int = 12,
        head_type: str = "linear",
        hidden_dim: int = 512,
        aggregation: str = "attention",
    ) -> None:
        super().__init__()

        self.backbone = models.resnet50()
        self.backbone.fc = nn.Linear(2048, 2048)

        self.aggregation = aggregation

        # Learned temporal attention pooling
        if aggregation == "attention":
            self.attention = nn.Sequential(
                nn.Linear(2048, 256),
                nn.ReLU(),
                nn.Linear(256, 1),
            )

        # Classification head
        if head_type == "linear":
            self.head = nn.Linear(2048, num_classes)
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(2048, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim // 2, num_classes),
            )
        else:
            raise ValueError(f"head_type must be 'linear' or 'mlp', got '{head_type}'")

    def load_encoder_weights(self, checkpoint_path: str, device: str = "cuda:0") -> None:
        """Load pretrained encoder weights from the multi-task UNet checkpoint.

        This loads only the ResNet50 backbone weights (stored under the key
        ``'resnet_state'`` in the checkpoint) for transfer learning.

        Args:
            checkpoint_path: Path to the encoder ``.pt`` checkpoint.
            device: Device to load onto.
        """
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
        if isinstance(checkpoint, dict) and "resnet_state" in checkpoint:
            self.backbone.load_state_dict(checkpoint["resnet_state"])
        else:
            # Try loading as a raw state dict
            self.backbone.load_state_dict(checkpoint)

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        """Forward pass on a video clip.

        Args:
            clip: Input tensor of shape ``(B, T, C, H, W)`` where
                ``B`` = batch size, ``T`` = number of frames (e.g. 32),
                ``C`` = 3, ``H = W = 224``.

        Returns:
            Class logits of shape ``(B, num_classes)``.
        """
        B, T, C, H, W = clip.shape

        # Process all frames through backbone at once
        clip = clip.view(B * T, C, H, W)
        features = self.backbone(clip)          # (B*T, 2048)
        features = features.view(B, T, -1)      # (B, T, 2048)

        # Temporal aggregation
        if self.aggregation == "mean":
            pooled = features.mean(dim=1)        # (B, 2048)
        elif self.aggregation == "max":
            pooled = features.max(dim=1)[0]      # (B, 2048)
        elif self.aggregation == "attention":
            attn_weights = self.attention(features)             # (B, T, 1)
            attn_weights = F.softmax(attn_weights, dim=1)
            pooled = (features * attn_weights).sum(dim=1)       # (B, 2048)
        else:
            raise ValueError(
                f"aggregation must be 'mean', 'max', or 'attention', got '{self.aggregation}'"
            )

        return self.head(pooled)
