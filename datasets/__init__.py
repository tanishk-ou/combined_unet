"""Dataset for low-light image enhancement and semantic segmentation."""
import os
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class COCOMultiTaskDataset(Dataset):
    """Loads paired low-light images, normal images, and segmentation masks."""

    IMAGENET_MEAN = [0.4700, 0.4468, 0.4076]
    IMAGENET_STD = [0.2692, 0.2646, 0.2801]

    def __init__(
        self,
        dark_path: str,
        normal_path: str,
        segmentation_path: str,
        input_size: int = 224,
        normalize_mean: list = None,
        normalize_std: list = None
    ) -> None:
        super().__init__()
        self.dark_path = dark_path
        self.normal_path = normal_path
        self.segmentation_path = segmentation_path
        self.input_size = input_size

        self.image_filenames = sorted(os.listdir(normal_path))

        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalize_mean or self.IMAGENET_MEAN,
                std=normalize_std or self.IMAGENET_STD
            )
        ])

        self.transform_loss = transforms.Compose([
            transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor()
        ])

    def __len__(self) -> int:
        return len(self.image_filenames)

    def __getitem__(self, idx: int) -> tuple:
        filename = self.image_filenames[idx]
        filename_no_ext = os.path.splitext(filename)[0]

        ll_image = self.transform(Image.open(os.path.join(self.dark_path, filename)).convert("RGB"))
        n_image = self.transform(Image.open(os.path.join(self.normal_path, filename)).convert("RGB"))
        n_image_loss = self.transform_loss(Image.open(os.path.join(self.normal_path, filename)).convert("RGB"))

        mask_path = os.path.join(self.segmentation_path, f'{filename_no_ext}.pt')
        mask = torch.load(mask_path, weights_only=True)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)

        mask = F.interpolate(mask.float(), size=(self.input_size, self.input_size), mode='nearest')
        mask = mask.squeeze().long()

        return ll_image, n_image, n_image_loss, mask

    def get_stats(self) -> dict:
        return {
            'num_samples': len(self),
            'input_size': self.input_size,
            'dark_path': self.dark_path,
            'normal_path': self.normal_path,
            'segmentation_path': self.segmentation_path
        }


def create_dataloader(
    dark_path: str,
    normal_path: str,
    segmentation_path: str,
    batch_size: int = 32,
    num_workers: int = 8,
    prefetch_factor: int = 2,
    input_size: int = 224,
    shuffle: bool = True
) -> tuple:
    """Create dataset and dataloader for training."""
    dataset = COCOMultiTaskDataset(
        dark_path=dark_path,
        normal_path=normal_path,
        segmentation_path=segmentation_path,
        input_size=input_size
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )

    return dataset, dataloader
