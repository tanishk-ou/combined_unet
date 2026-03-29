"""Loss functions for multi-task learning."""
import math
import torch
from torch import nn
from torchmetrics.image import StructuralSimilarityIndexMeasure


class MultiTaskLoss(nn.Module):
    """Combined segmentation (cross-entropy) and enhancement (SSIM + L1) loss."""

    def __init__(
        self,
        ssim_weight: float = 0.84,
        mae_weight: float = 0.16,
        seg_dark_weight: float = 0.5,
        seg_normal_weight: float = 0.5,
        enh_dark_weight: float = 1.0,
        enh_normal_weight: float = 0.2,
        device: str = "cuda:0"
    ) -> None:
        super().__init__()
        self.ssim_weight = ssim_weight
        self.mae_weight = mae_weight
        self.seg_dark_weight = seg_dark_weight
        self.seg_normal_weight = seg_normal_weight
        self.enh_dark_weight = enh_dark_weight
        self.enh_normal_weight = enh_normal_weight

        self.criterion_seg = nn.CrossEntropyLoss()
        self.criterion_enh = nn.L1Loss()
        self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.device = device

    def forward(
        self,
        seg_dark: torch.Tensor,
        seg_normal: torch.Tensor,
        enh_dark: torch.Tensor,
        enh_normal: torch.Tensor,
        normal_image: torch.Tensor,
        masks: torch.Tensor
    ) -> dict:
        loss_seg_dark = self.criterion_seg(seg_dark, masks)
        loss_seg_normal = self.criterion_seg(seg_normal, masks)
        seg_loss = (self.seg_dark_weight * loss_seg_dark +
                    self.seg_normal_weight * loss_seg_normal)

        ssim_dark = self.ssim_metric(enh_dark, normal_image)
        ssim_normal = self.ssim_metric(enh_normal, normal_image)

        loss_enh_dark = (self.ssim_weight * (1 - ssim_dark) +
                         self.mae_weight * self.criterion_enh(enh_dark, normal_image))
        loss_enh_normal = (self.ssim_weight * (1 - ssim_normal) +
                           self.mae_weight * self.criterion_enh(enh_normal, normal_image))

        enh_loss = (self.enh_dark_weight * loss_enh_dark +
                    self.enh_normal_weight * loss_enh_normal)

        total_loss = seg_loss + enh_loss

        return {
            'total_loss': total_loss,
            'seg_loss': seg_loss,
            'enh_loss': enh_loss,
            'seg_dark_loss': loss_seg_dark,
            'seg_normal_loss': loss_seg_normal,
            'enh_dark_loss': loss_enh_dark,
            'enh_normal_loss': loss_enh_normal
        }


class AdaptiveGradientClipping:
    """Epoch-dependent gradient clipping schedule for backbone parameters."""

    @staticmethod
    def get_clip_norm(epoch: int) -> float:
        x = float(epoch)
        x = max(0.0, min(1000.0, x))
        log_part = math.log1p(x / 40.0)
        tail_boost = (x / 1000.0) ** 3
        return 0.85 * log_part + 2.8 * tail_boost
