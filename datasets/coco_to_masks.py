"""Convert COCO annotations to semantic segmentation masks."""
import os
import json
import numpy as np
import torch
import cv2
from pathlib import Path
from tqdm import tqdm


def coco_to_semantic_masks(
    coco_annotation_file: str,
    panoptic_dir: str,
    output_dir: str,
    input_size: int = 224,
    num_classes: int = 81
) -> None:
    """
    Convert COCO panoptic annotations to semantic masks in PyTorch format.

    Args:
        coco_annotation_file: Path to COCO annotation JSON file
        panoptic_dir: Directory containing panoptic PNG files
        output_dir: Output directory for .pt mask files
        input_size: Target mask size (input_size × input_size)
        num_classes: Number of classes (80 COCO + 1 background)
    """
    try:
        from pycocotools.coco import COCO
    except ImportError:
        print("Error: pycocotools not installed. Install with:")
        print("  pip install pycocotools")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Load COCO annotation
    print(f"Loading COCO annotations from {coco_annotation_file}")
    coco = COCO(coco_annotation_file)

    # Get image IDs
    image_ids = coco.getImgIds()
    print(f"Found {len(image_ids)} images")

    # Category mapping (COCO: 1-80, Ours: 1-80, 0=background)
    categories = coco.loadCats(coco.getCatIds())
    cat_id_to_label = {cat['id']: cat['id'] for cat in categories}

    processed = 0
    skipped = 0

    for image_id in tqdm(image_ids, desc="Converting annotations"):
        image = coco.loadImgs(image_id)[0]
        filename = image['file_name']
        img_h, img_w = image['height'], image['width']

        # Initialize mask with background (0)
        mask = np.zeros((img_h, img_w), dtype=np.int64)

        # Load annotations for this image
        ann_ids = coco.getAnnIds(imgIds=image_id)
        anns = coco.loadAnns(ann_ids)

        if not anns:
            skipped += 1
            continue

        # Sort by area (largest first) to handle overlaps
        anns = sorted(anns, key=lambda x: x.get('area', 0), reverse=True)

        for ann in anns:
            cat_id = ann['category_id']  # COCO: 1-indexed (1-80)

            if cat_id not in cat_id_to_label:
                continue

            # Decode segmentation
            if isinstance(ann['segmentation'], list):
                # RLE format
                try:
                    from pycocotools import mask as coco_mask
                    rle = coco_mask.frPyObjects(ann['segmentation'], img_h, img_w)
                    seg_mask = coco_mask.decode(rle)
                    if seg_mask.ndim == 3:
                        seg_mask = seg_mask[:, :, 0]
                except Exception as e:
                    print(f"Error decoding segmentation for image {image_id}: {e}")
                    continue
            else:
                # Polygon format (usually empty or problematic)
                continue

            # Fill mask (COCO categories are 1-indexed, keep as is)
            mask[seg_mask == 1] = cat_id  # Values: 1-80

        # Resize mask to input_size × input_size using nearest neighbor
        mask_resized = cv2.resize(
            mask.astype(np.float32),
            (input_size, input_size),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.int64)

        # Convert to tensor and save
        mask_tensor = torch.from_numpy(mask_resized)

        # Save with same stem as image
        stem = os.path.splitext(filename)[0]
        output_path = os.path.join(output_dir, f"{stem}.pt")

        torch.save(mask_tensor, output_path)
        processed += 1

    print(f"Processed {processed} images")
    print(f"Skipped {skipped} images (no annotations)")
    print(f"Output: {output_dir}")


def coco_to_instance_masks(
    coco_annotation_file: str,
    output_dir: str,
    input_size: int = 224
) -> None:
    """
    Alternative: Save as instance masks (each instance gets unique ID).

    Args:
        coco_annotation_file: Path to COCO annotation file
        output_dir: Output directory
        input_size: Target size
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools import mask as coco_mask
    except ImportError:
        print("Error: pycocotools not installed.")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    coco = COCO(coco_annotation_file)

    instance_id = 0
    for image_id in tqdm(coco.getImgIds(), desc="Converting to instance masks"):
        image = coco.loadImgs(image_id)[0]
        img_h, img_w = image['height'], image['width']

        # Initialize with 0 (background)
        mask = np.zeros((img_h, img_w), dtype=np.int64)

        ann_ids = coco.getAnnIds(imgIds=image_id)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            instance_id += 1
            seg_mask = coco_mask.decode(coco_mask.frPyObjects(
                ann['segmentation'], img_h, img_w
            ))
            if seg_mask.ndim == 3:
                seg_mask = seg_mask[:, :, 0]

            mask[seg_mask == 1] = instance_id

        # Resize
        mask_resized = cv2.resize(
            mask.astype(np.float32),
            (input_size, input_size),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.int64)

        stem = os.path.splitext(image['file_name'])[0]
        torch.save(torch.from_numpy(mask_resized),
                   os.path.join(output_dir, f"{stem}.pt"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Convert COCO to semantic masks")
    parser.add_argument("--annotation", type=str, required=True,
                        help="Path to COCO annotation JSON")
    parser.add_argument("--panoptic_dir", type=str, default=None,
                        help="Path to panoptic annotations (optional)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for masks")
    parser.add_argument("--input_size", type=int, default=224,
                        help="Target mask size")
    parser.add_argument("--mode", type=str, default="semantic",
                        choices=["semantic", "instance"],
                        help="Mask type")

    args = parser.parse_args()

    if args.mode == "semantic":
        coco_to_semantic_masks(
            args.annotation,
            args.panoptic_dir or args.annotation,
            args.output,
            args.input_size
        )
    else:
        coco_to_instance_masks(
            args.annotation,
            args.output,
            args.input_size
        )
