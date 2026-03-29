# Dataset Preparation Guide

## Dataset Overview

The training dataset requires **three aligned components**:

1. **Low-light images** - Synthetically darkened using statistical pipeline
2. **Normal-light images** - Original images (ground truth for enhancement)
3. **Segmentation masks** - Per-pixel class labels (224×224, .pt format)

All images must be **aligned** (same filename) for corresponding pairs.

## Data Structure

```
data/
├── coco_final_dark/              # Low-light images
│   ├── 000000000139.jpg          # ← These filenames must match
│   ├── 000000000285.jpg
│   └── ...
├── coco_original/                # Normal-light images
│   ├── 000000000139.jpg          # ← Same filenames
│   ├── 000000000285.jpg
│   └── ...
└── coco_semantic_masks/          # Segmentation masks (224×224)
    ├── 000000000139.pt           # ← PyTorch tensors, NOT images
    ├── 000000000285.pt
    └── ...
```

## Step 1: Prepare Base COCO Dataset

### Download COCO 2014

```bash
# Create directory
mkdir -p data/annotations data/images

# Download COCO 2014 Training Set (123GB)
# From: https://cocoapi.github.io/cocoapi/
# Or use AWS S3:

wget http://mscoco.org/dataset/captions-train2014.zip  # (30 MB)
wget http://images.cocoapi.org/zips/train2014.zip      # (123 GB)

unzip train2014.zip -d data/images/
unzip captions-train2014.zip -d data/annotations/
```

### Extract Subset (Optional)

For faster iteration during development:

```python
# sample_coco.py
import os
import shutil
import random

source_dir = "data/images/train2014"
dest_dir = "data/images/train2014_small"
os.makedirs(dest_dir, exist_ok=True)

images = os.listdir(source_dir)
sample = random.sample(images, 10000)  # Sample 10k images

for img in sample:
    shutil.copy(os.path.join(source_dir, img),
                os.path.join(dest_dir, img))

print(f"Sampled {len(sample)} images to {dest_dir}")
```

## Step 2: Generate Low-Light Images

Use the [lowlight-synthesis](https://github.com/tanishk-ou/lowlight-synthesis) pipeline.

### Setup lowlight-synthesis

```bash
# Clone repository
git clone https://github.com/tanishk-ou/lowlight-synthesis.git
cd lowlight-synthesis
pip install -r requirements.txt
```

### Run Darkening Pipeline

```python
# darken_coco.py
from lowlight_synthesis import (
    StatisticalDarkening,
    SensorSimulation,
    PerceptualAdjustment
)
import os
from PIL import Image
import numpy as np
from tqdm import tqdm

source_dir = "data/images/train2014"
output_dir = "data/coco_final_dark"
os.makedirs(output_dir, exist_ok=True)

# Initialize pipeline
darkener = StatisticalDarkening(
    illumination_factor=0.15,  # Darken to 15% brightness
    add_noise=True
)

sensor_sim = SensorSimulation()
perceptual = PerceptualAdjustment()

# Process each image
for filename in tqdm(os.listdir(source_dir)):
    if not filename.endswith(('.jpg', '.png')):
        continue

    # Load image
    img_path = os.path.join(source_dir, filename)
    img = Image.open(img_path).convert('RGB')

    # Apply darkening pipeline
    img_np = np.array(img) / 255.0  # Convert to [0, 1]

    # Step 1: Convert to raw
    raw = sensor_sim.srgb_to_raw(img_np)

    # Step 2: Add sensor noise
    raw_noisy = sensor_sim.add_sensor_noise(raw)

    # Step 3: Darken illumination
    dark_img = darkener.darken(sensor_sim.raw_to_linear_rgb(raw_noisy))

    # Step 4: Perceptual adjustments
    final_img = perceptual.adjust(dark_img)

    # Save
    final_pil = Image.fromarray((final_img * 255).astype(np.uint8))
    final_pil.save(os.path.join(output_dir, filename))

print(f"Darkened {len(os.listdir(output_dir))} images to {output_dir}")
```

**Alternative**: Use precomputed darkening from the lowlight-synthesis repository.

## Step 3: Generate Segmentation Masks

Convert COCO panoptic/instance segmentation to semantic masks in PyTorch format.

### Download COCO Annotations

```bash
# Panoptic segmentation annotations
wget http://images.cocoapi.org/panoptic/panoptic_annotations_trainval2014.zip
unzip panoptic_annotations_trainval2014.zip -d data/annotations/
```

### Create Semantic Masks

```python
# coco_to_masks.py
import json
import os
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as coco_mask
import cv2
from tqdm import tqdm

# Paths
anno_file = "data/annotations/instances_train2014.json"
panoptic_dir = "data/annotations/panoptic_2014/train2014"
output_dir = "data/coco_semantic_masks"
input_size = 224

os.makedirs(output_dir, exist_ok=True)

# Load COCO annotations
coco = COCO(anno_file)

# COCO has 80 object classes + 1 background = 81 total
# Mapping: class_id ∈ [0, 80], 0 = background

processed = 0
for img_id in tqdm(coco.getImgIds()):
    img = coco.loadImgs(img_id)[0]
    filename = img['file_name']
    img_h, img_w = img['height'], img['width']

    # Create semantic mask
    mask = np.zeros((img_h, img_w), dtype=np.int32)

    # Load annotations
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)

    for ann in anns:
        cat_id = ann['category_id']  # COCO: 1-indexed (1-80)
        seg_mask = coco_mask.decode(ann['segmentation'])

        # Fill mask (convert to 0-indexed)
        mask[seg_mask == 1] = cat_id  # Keep as 1-80, 0 is background

    # Interpolate to input_size × input_size using nearest neighbor
    mask_resized = cv2.resize(
        mask.astype(np.float32),
        (input_size, input_size),
        interpolation=cv2.INTER_NEAREST
    ).astype(np.int64)

    # Convert to PyTorch tensor and save
    mask_tensor = torch.from_numpy(mask_resized)

    # Save as .pt file
    stem = os.path.splitext(filename)[0]
    output_path = os.path.join(output_dir, f"{stem}.pt")
    torch.save(mask_tensor, output_path)

    processed += 1

print(f"Processed {processed} images to {output_dir}")
```

### Handle Multiple Instances per Pixel

**Issue**: Multiple annotations can overlap at same pixel.

**Solution** (Priority-based):
```python
# Priority: Use largest instance area
if overlap:
    mask[seg_mask == 1] = cat_id  # Overwrites smaller instances
```

Or use **majority voting**:
```python
for ann in sorted(anns, key=lambda x: x['area'], reverse=True):
    cat_id = ann['category_id']
    seg_mask = coco_mask.decode(ann['segmentation'])
    mask[seg_mask == 1] = cat_id  # Later iterations overwrite earlier ones
```

## Step 4: Verify Dataset

Check that all three components are aligned:

```python
# verify_dataset.py
import os
import torch

dark_dir = "data/coco_final_dark"
normal_dir = "data/coco_original"
mask_dir = "data/coco_semantic_masks"

dark_files = set(f for f in os.listdir(dark_dir) if not f.startswith('.'))
normal_files = set(f for f in os.listdir(normal_dir) if not f.startswith('.'))
mask_files = set(os.path.splitext(f)[0] for f in os.listdir(mask_dir) if not f.startswith('.'))

# Convert to same format for comparison
dark_stems = set(os.path.splitext(f)[0] for f in dark_files)
normal_stems = set(os.path.splitext(f)[0] for f in normal_files)

# Check alignment
total = len(dark_stems & normal_stems & mask_files)
missing_normal = dark_stems - normal_stems
missing_masks = dark_stems - mask_files

print(f"Total aligned samples: {total}")
print(f"Missing in normal-light: {len(missing_normal)}")
print(f"Missing masks: {len(missing_masks)}")

# Check sample mask
if mask_files:
    sample_mask = torch.load(os.path.join(mask_dir, list(mask_files)[0] + ".pt"))
    print(f"Sample mask shape: {sample_mask.shape}")
    print(f"Mask value range: [{sample_mask.min()}, {sample_mask.max()}]")
    print(f"Expected range: [0, 80] (0=background, 1-80=COCO classes)")
```

Expected output:
```
Total aligned samples: 82783
Missing in normal-light: 0
Missing masks: 0
Sample mask shape: torch.Size([224, 224])
Mask value range: [0, 80]
Expected range: [0, 80]
```

## Step 5: Dataset Class Integration

The dataset class handles mask interpolation automatically:

```python
from datasets import COCOMultiTaskDataset

dataset = COCOMultiTaskDataset(
    dark_path="data/coco_final_dark",
    normal_path="data/coco_original",
    segmentation_path="data/coco_semantic_masks",
    input_size=224
)

# Verify
sample = dataset[0]
ll_image, n_image, n_image_loss, mask = sample

print(f"Low-light image: {ll_image.shape}")  # (3, 224, 224)
print(f"Normal image: {n_image.shape}")      # (3, 224, 224)
print(f"Mask: {mask.shape}")                  # (224, 224)
print(f"Mask dtype: {mask.dtype}")            # torch.int64
print(f"Classes in mask: {mask.unique()[:10]}")  # Sample of classes
```

### Automatic Mask Interpolation

The dataset handles non-224 masks:

```python
# If original mask is different size:
# E.g., (512, 512) → (224, 224)

mask_original = torch.randint(0, 81, (512, 512))  # Original size

# Dataset automatically:
# 1. Converts to float for interpolation
# 2. Uses nearest neighbor (preserves class indices)
# 3. Converts back to int64

mask_interpolated = F.interpolate(
    mask_original.float().unsqueeze(0).unsqueeze(0),
    size=(224, 224),
    mode='nearest'
).squeeze(0).squeeze(0).long()

# Result: (224, 224), values still in [0, 80]
```

## Dataset Statistics

Example COCO subset (82k images):

| Metric | Value |
|--------|-------|
| Total images | 82,783 |
| Image format | JPEG (224×224 after resize) |
| Total size (dark) | ~12 GB |
| Total size (normal) | ~12 GB |
| Total size (masks) | ~2 GB (.pt files) |
| Classes | 80 (+ background) = 81 |
| Average class frequency | ~1000 instances per image |

## Troubleshooting

### Issue: Masks have values outside [0, 80]

**Cause**: Incorrect COCO class mapping

**Fix**:
```python
# Ensure mapping is 0-indexed:
# COCO categories: 1-80 (1-indexed)
# Our labels: 0-80 (0-indexed, 0=background)

# If mask has values [1, 80]:
mask = mask - 1  # Convert to [0, 79]

# If mask has values [0, 80]: Already correct!
```

### Issue: Interpolated masks have wrong values

**Fix**: Use `F.interpolate` with `mode='nearest'`:
```python
mask = F.interpolate(
    mask.float().unsqueeze(0).unsqueeze(0),
    size=(224, 224),
    mode='nearest'  # ← Important!
).long()
```

Bilinear interpolation creates invalid class values!

### Issue: Missing images between datasets

```bash
# Find misaligned files
comm -23 \
  <(ls data/coco_final_dark | sed 's/\.[^.]*$//' | sort) \
  <(ls data/coco_original | sed 's/\.[^.]*$//' | sort)

# Delete unaligned
for f in found_misaligned; do
  rm "data/coco_final_dark/$f".*
done
```

### Issue: Mask file format

Ensure saving as `.pt` (PyTorch):
```python
# ✓ Correct
torch.save(mask_tensor, "mask.pt")

# ✗ Wrong (PNG loses range info)
Image.fromarray(mask.numpy()).save("mask.png")
```

## Memory Considerations

### Loading Strategy

The dataset loads one sample at a time (streaming):

```python
# Per-sample memory:
# - Low-light image: 3 × 224 × 224 × 4 bytes = 600 KB (FP32)
# - Normal image: 600 KB
# - Normal for loss: 600 KB
# - Mask: 224 × 224 × 8 bytes = 400 KB (int64)
# Total per sample: ~2.2 MB

# Batch of 32: ~70 MB (acceptable)
```

### Optimization

For limited memory:

```yaml
dataset:
  num_workers: 2        # Reduce from 8
  prefetch_factor: 1    # Reduce from 2

training:
  batch_size: 16        # Reduce from 32
```

## Data Augmentation

Optional: Add during training:

```python
from torchvision.transforms import (
    RandomRotation,
    RandomHorizontalFlip,
    ColorJitter,
    RandomAffine
)

augmentation = transforms.Compose([
    RandomHorizontalFlip(p=0.5),
    RandomRotation(degrees=5),
    ColorJitter(brightness=0.1, contrast=0.1),
])
```

## Next Steps

1. Run dataset verification
2. Update `config/config.yaml` with dataset paths
3. Start training: `python train.py`

For issues during dataset preparation, open an issue on GitHub.
