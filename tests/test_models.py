"""Tests for model architectures."""
import pytest
import torch
from models.encoder import Encoder, create_encoder
from models.decoder import UpProjection
from models import CombinedUNetModel
from torchvision import models


def test_encoder_forward():
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.fc = torch.nn.Linear(2048, 2048)
    encoder = Encoder(resnet)

    x = torch.randn(2, 3, 224, 224)
    outputs = encoder(x)

    assert isinstance(outputs, dict)
    for key in ['conv1', 'layer1', 'layer2', 'layer3', 'layer4', 'features']:
        assert key in outputs

    assert outputs['conv1'].shape == (2, 64, 112, 112)
    assert outputs['layer1'].shape == (2, 256, 56, 56)
    assert outputs['layer2'].shape == (2, 512, 28, 28)
    assert outputs['layer3'].shape == (2, 1024, 14, 14)
    assert outputs['layer4'].shape == (2, 2048, 7, 7)
    assert outputs['features'].shape == (2, 2048)


def test_encoder_spatial_dims():
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet.fc = torch.nn.Linear(2048, 2048)
    encoder = Encoder(resnet)

    out = encoder(torch.randn(1, 3, 224, 224))

    assert out['conv1'].shape[2:] == (112, 112)
    assert out['layer1'].shape[2:] == (56, 56)
    assert out['layer2'].shape[2:] == (28, 28)
    assert out['layer3'].shape[2:] == (14, 14)
    assert out['layer4'].shape[2:] == (7, 7)


def test_up_projection():
    up = UpProjection(256, 128, dropout=0.5)
    x = torch.randn(2, 256, 28, 28)
    assert up(x).shape == (2, 128, 56, 56)


def test_up_projection_no_dropout():
    up = UpProjection(2048, 512)
    x = torch.randn(2, 2048, 14, 14)
    assert up(x).shape == (2, 512, 28, 28)


def test_combined_unet_forward():
    encoder = create_encoder(device="cpu")
    model = CombinedUNetModel(encoder, num_classes=81)

    seg, enh = model(torch.randn(2, 3, 224, 224))

    assert seg.shape == (2, 81, 224, 224)
    assert enh.shape == (2, 3, 224, 224)
    assert enh.min() >= 0 and enh.max() <= 1


def test_weight_sharing_structure():
    encoder = create_encoder(device="cpu")
    model = CombinedUNetModel(encoder, num_classes=81)

    # Shared blocks
    for name in ['decoder_block1', 'decoder_block3', 'decoder_block5']:
        assert hasattr(model, name)

    # Task-specific blocks should not share parameters
    seg2 = set(id(p) for p in model.decoder_block2_seg.parameters())
    enh2 = set(id(p) for p in model.decoder_block2_enh.parameters())
    assert len(seg2 & enh2) == 0

    seg4 = set(id(p) for p in model.decoder_block4_seg.parameters())
    enh4 = set(id(p) for p in model.decoder_block4_enh.parameters())
    assert len(seg4 & enh4) == 0


def test_parameter_groups():
    encoder = create_encoder(device="cpu")
    model = CombinedUNetModel(encoder, num_classes=81)

    backbone = model.get_backbone_parameters()
    decoder = model.get_decoder_parameters()

    backbone_ids = set(id(p) for p in backbone)
    decoder_ids = set(id(p) for p in decoder)

    assert len(backbone_ids & decoder_ids) == 0

    fc_ids = set(id(p) for p in model.encoder.base.fc.parameters())
    assert fc_ids.issubset(decoder_ids)
    assert len(fc_ids & backbone_ids) == 0

    all_ids = set(id(p) for p in model.parameters())
    assert all_ids == backbone_ids | decoder_ids


def test_training_mode():
    model = CombinedUNetModel(create_encoder(device="cpu"))
    model.train()
    assert model.training
    model.eval()
    assert not model.training


def test_deterministic_output():
    model = CombinedUNetModel(create_encoder(device="cpu"), num_classes=81)
    model.eval()

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        seg1, enh1 = model(x)
        seg2, enh2 = model(x)

    assert torch.allclose(seg1, seg2, atol=1e-5)
    assert torch.allclose(enh1, enh2, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
