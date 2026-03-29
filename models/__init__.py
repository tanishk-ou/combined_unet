"""Combined multi-task model with weight-sharing decoder."""
import torch
from torch import nn
from .encoder import Encoder
from .decoder import UpProjection


class CombinedUNetModel(nn.Module):
    """
    Multi-task UNet with partial weight sharing between decoders.

    Shared blocks (1, 3, 5) process both tasks via batch concatenation.
    Task-specific blocks (2, 4) have separate weights per task.
    """

    def __init__(self, encoder: Encoder, num_classes: int = 81) -> None:
        super().__init__()
        self.encoder = encoder

        # Shared decoder blocks
        self.decoder_block1 = UpProjection(4096, 1024, dropout=0.5)
        self.decoder_block3 = UpProjection(1024, 256, dropout=0.5)
        self.decoder_block5 = UpProjection(128, 32, dropout=0.5)

        # Task-specific decoder blocks
        self.decoder_block2_seg = UpProjection(2048, 512)
        self.decoder_block2_enh = UpProjection(2048, 512)
        self.decoder_block4_seg = UpProjection(512, 64)
        self.decoder_block4_enh = UpProjection(512, 64)

        # Output heads
        self.final_conv_seg = nn.Conv2d(32, num_classes, kernel_size=3, stride=1, padding=1)
        self.final_conv_enh = nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1)
        self.final_activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> tuple:
        f_maps = self.encoder(x)

        decoder_input = torch.cat(
            [f_maps['layer4'],
             f_maps['features'].unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 7, 7)],
            dim=1
        )
        out = self.decoder_block1(decoder_input)
        out = torch.cat([out, f_maps['layer3']], dim=1)

        out_seg = self.decoder_block2_seg(out)
        out_enh = self.decoder_block2_enh(out)

        out = torch.cat([out_seg, out_enh], dim=0)
        out = torch.cat([out, f_maps['layer2'].repeat(2, 1, 1, 1)], dim=1)

        out = self.decoder_block3(out)
        out = torch.cat([out, f_maps['layer1'].repeat(2, 1, 1, 1)], dim=1)

        out_seg, out_enh = out.chunk(2, dim=0)
        out_seg = self.decoder_block4_seg(out_seg)
        out_enh = self.decoder_block4_enh(out_enh)

        out = torch.cat([out_seg, out_enh], dim=0)
        out = torch.cat([out, f_maps['conv1'].repeat(2, 1, 1, 1)], dim=1)

        out = self.decoder_block5(out)
        out_seg, out_enh = out.chunk(2, dim=0)

        return (
            self.final_conv_seg(out_seg),
            self.final_activation(self.final_conv_enh(out_enh))
        )

    def get_backbone_parameters(self) -> list:
        """Pretrained ResNet parameters excluding fc. Lower LR group."""
        decoder_and_fc = self.get_decoder_parameters()
        decoder_and_fc_ids = set(id(p) for p in decoder_and_fc)
        return [p for p in self.parameters() if id(p) not in decoder_and_fc_ids]

    def get_decoder_parameters(self) -> list:
        """Decoder + encoder fc parameters. Higher LR group."""
        params = []
        for name, param in self.named_parameters():
            if (not name.startswith('encoder.')) or ('fc' in name):
                params.append(param)
        return params
