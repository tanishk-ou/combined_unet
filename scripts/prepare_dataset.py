"""Dataset preparation utilities."""
import os
import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def verify_dataset(dark_dir: str, normal_dir: str, mask_dir: str) -> dict:
    """
    Verify dataset alignment and integrity.

    Args:
        dark_dir: Directory with low-light images
        normal_dir: Directory with normal-light images
        mask_dir: Directory with segmentation masks

    Returns:
        Dictionary with verification stats
    """
    dark_files = set(os.path.splitext(f)[0] for f in os.listdir(dark_dir)
                     if f.lower().endswith(('.jpg', '.png', '.jpeg')))
    normal_files = set(os.path.splitext(f)[0] for f in os.listdir(normal_dir)
                       if f.lower().endswith(('.jpg', '.png', '.jpeg')))
    mask_files = set(os.path.splitext(f)[0] for f in os.listdir(mask_dir)
                     if f.endswith('.pt'))

    aligned = dark_files & normal_files & mask_files
    missing_normal = dark_files - normal_files
    missing_masks = dark_files - mask_files

    stats = {
        'total_aligned': len(aligned),
        'total_dark': len(dark_files),
        'total_normal': len(normal_files),
        'total_masks': len(mask_files),
        'missing_in_normal': len(missing_normal),
        'missing_masks': len(missing_masks),
    }

    # Check sample mask
    if mask_files:
        sample_mask = torch.load(os.path.join(mask_dir, list(mask_files)[0] + ".pt"),
                                 weights_only=True)
        stats['sample_mask_shape'] = sample_mask.shape
        stats['mask_dtype'] = str(sample_mask.dtype)
        stats['mask_min'] = int(sample_mask.min())
        stats['mask_max'] = int(sample_mask.max())

    return stats


def interpolate_masks(input_dir: str, output_dir: str, target_size: int = 224,
                     force: bool = False) -> None:
    """
    Interpolate segmentation masks to target size.

    Args:
        input_dir: Directory with original masks (.pt files)
        output_dir: Directory to save interpolated masks
        target_size: Target size (target_size, target_size)
        force: Overwrite existing files
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for mask_file in tqdm(os.listdir(input_dir), desc="Interpolating masks"):
        if not mask_file.endswith('.pt'):
            continue

        output_path = os.path.join(output_dir, mask_file)

        if os.path.exists(output_path) and not force:
            continue

        # Load mask
        mask = torch.load(os.path.join(input_dir, mask_file), weights_only=True)

        # Ensure 2D
        if mask.ndim == 3:
            mask = mask.squeeze(0)

        # Interpolate
        if mask.shape != (target_size, target_size):
            mask_np = mask.numpy() if isinstance(mask, torch.Tensor) else mask
            mask_resized = cv2.resize(mask_np.astype(np.float32),
                                      (target_size, target_size),
                                      interpolation=cv2.INTER_NEAREST).astype(np.int64)
            mask = torch.from_numpy(mask_resized)

        # Save
        torch.save(mask, output_path)


def create_dataset_split(aligned_files: list, output_file: str,
                        train_ratio: float = 0.8) -> dict:
    """
    Create train/val/test split.

    Args:
        aligned_files: List of aligned file stems
        output_file: Path to save split JSON
        train_ratio: Ratio for training set

    Returns:
        Dictionary with split information
    """
    import random
    import json

    random.shuffle(aligned_files)
    n = len(aligned_files)
    n_train = int(n * train_ratio)
    n_val = (n - n_train) // 2
    n_test = n - n_train - n_val

    split = {
        'train': aligned_files[:n_train],
        'val': aligned_files[n_train:n_train + n_val],
        'test': aligned_files[n_train + n_val:],
    }

    split_info = {
        'total': n,
        'train': len(split['train']),
        'val': len(split['val']),
        'test': len(split['test']),
        'train_ratio': train_ratio,
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(split, f, indent=2)

    return split_info


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Dataset preparation utilities")
    parser.add_argument("--verify", action="store_true", help="Verify dataset")
    parser.add_argument("--dark", type=str, help="Path to low-light images")
    parser.add_argument("--normal", type=str, help="Path to normal-light images")
    parser.add_argument("--masks", type=str, help="Path to segmentation masks")

    args = parser.parse_args()

    if args.verify and args.dark and args.normal and args.masks:
        stats = verify_dataset(args.dark, args.normal, args.masks)
        for key, value in stats.items():
            print(f"{key}: {value}")
