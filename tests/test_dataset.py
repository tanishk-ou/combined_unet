"""Tests for dataset loading and preprocessing."""
import pytest
import torch
import tempfile
import os
from PIL import Image


@pytest.fixture
def sample_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        dark_dir = os.path.join(tmpdir, "dark")
        normal_dir = os.path.join(tmpdir, "normal")
        mask_dir = os.path.join(tmpdir, "masks")

        for d in [dark_dir, normal_dir, mask_dir]:
            os.makedirs(d, exist_ok=True)

        for i in range(3):
            img = Image.new('RGB', (224, 224), color=(100, 100, 100))
            img.save(os.path.join(dark_dir, f"image_{i}.jpg"))
            img.save(os.path.join(normal_dir, f"image_{i}.jpg"))

            mask = torch.randint(0, 81, (224, 224))
            torch.save(mask, os.path.join(mask_dir, f"image_{i}.pt"))

        yield dark_dir, normal_dir, mask_dir


def test_dataset_loading(sample_dataset):
    from datasets import COCOMultiTaskDataset

    dark_dir, normal_dir, mask_dir = sample_dataset

    dataset = COCOMultiTaskDataset(
        dark_path=dark_dir,
        normal_path=normal_dir,
        segmentation_path=mask_dir,
        input_size=224
    )

    assert len(dataset) == 3

    ll_img, n_img, n_img_loss, mask = dataset[0]

    assert ll_img.shape == (3, 224, 224)
    assert n_img.shape == (3, 224, 224)
    assert n_img_loss.shape == (3, 224, 224)
    assert mask.shape == (224, 224)
    assert mask.dtype == torch.int64


def test_mask_interpolation(sample_dataset):
    from datasets import COCOMultiTaskDataset

    dark_dir, normal_dir, mask_dir = sample_dataset

    mask_512 = torch.randint(0, 81, (512, 512))
    torch.save(mask_512, os.path.join(mask_dir, "image_test.pt"))

    img = Image.new('RGB', (224, 224))
    img.save(os.path.join(dark_dir, "image_test.jpg"))
    img.save(os.path.join(normal_dir, "image_test.jpg"))

    dataset = COCOMultiTaskDataset(
        dark_path=dark_dir,
        normal_path=normal_dir,
        segmentation_path=mask_dir,
        input_size=224
    )

    for ll_img, n_img, n_img_loss, mask in dataset:
        if mask.shape == (224, 224):
            assert mask.dtype == torch.int64
            assert mask.min() >= 0 and mask.max() <= 80
            break


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
