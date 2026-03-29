# Low-Light Multi-Task UNet

A production-ready PyTorch implementation of a multi-task learning model for simultaneous **low-light image enhancement** and **semantic segmentation**.

## Overview

This project combines encoder-decoder architecture for two complementary tasks:
- **Image Enhancement**: Restore low-light images to normal brightness while preserving details
- **Semantic Segmentation**: Predict pixel-level class labels for scene understanding

The model uses a **shared ResNet50 encoder** with **dual UNet decoders** — one for each task.

### Key Features
✅ Multi-task learning with partial weight sharing between decoders  
✅ Batch-dimension trick for efficient shared processing  
✅ Differential learning rates (backbone vs decoder+fc)  
✅ Mixed precision training (AMP) for efficiency  
✅ Gradient accumulation for large effective batch sizes  
✅ Adaptive gradient clipping per epoch  
✅ Early stopping with patience  
✅ Full checkpoint resume (model + optimizer + scheduler + scaler)  
✅ Comprehensive configuration via YAML  
✅ Inference API with batch prediction support  

## Installation

### Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU support)
- PyTorch 2.0+

### Setup

```bash
# Clone repository
git clone https://github.com/tanishk-ou/lowlight-multitask-unet.git
cd lowlight-multitask-unet

# Install dependencies
pip install -r requirements.txt

# Optional: Install in development mode
pip install -e ".[dev]"
```

## Dataset Preparation

### Data Structure

The training dataset requires three components:

```
data/
├── coco_final_dark/          # Low-light images (synthetically darkened)
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── coco_original/            # Normal-light images (ground truth)
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── coco_semantic_masks/      # Segmentation masks (.pt format)
    ├── image1.pt
    ├── image2.pt
    └── ...
```

### Dataset Preparation Guide

For detailed dataset preparation, including:
- How to darken images using the [lowlight-synthesis](https://github.com/tanishk-ou/lowlight-synthesis) pipeline
- Converting COCO annotations to semantic masks
- Interpolating masks to target resolution

See [DATASET.md](docs/DATASET.md)

## Quick Start

### Pretrained Weights

A pretrained checkpoint is included at `checkpoints/ll_encoder_multi_task(299).pt`, trained for 300 epochs on COCO. You can use it directly for inference without training.

### 1. Configure Training

Edit `config/config.yaml`:

```yaml
dataset:
  dark_path: "/path/to/coco_final_dark"
  normal_path: "/path/to/coco_original"
  segmentation_path: "/path/to/coco_semantic_masks"

training:
  batch_size: 32
  epochs: 1000

device: "cuda:0"  # or cuda:1, cpu, etc.
```

### 2. Train Model

```bash
python train.py --config config/config.yaml
```

Resume from checkpoint:
```bash
python train.py --config config/config.yaml --resume checkpoints/checkpoint_epoch_0500.pt
```

### 3. Run Inference

```bash
python inference.py \
  --checkpoint "checkpoints/ll_encoder_multi_task(299).pt" \
  --image path/to/lowlight_image.jpg \
  --save_enhanced \
  --save_mask \
  --output_dir ./results
```

Batch inference:
```bash
python inference.py \
  --checkpoint "checkpoints/ll_encoder_multi_task(299).pt" \
  --image_dir path/to/images/ \
  --save_enhanced \
  --save_mask
```

## Architecture

For detailed architecture explanation, see [ARCHITECTURE.md](docs/ARCHITECTURE.md)

### High-Level Overview

```
Input (Low-light image, 224×224)
        ↓
   ResNet50 Encoder (pretrained)
        ↓
   Feature maps at 5 scales
        ↓
   ┌─── Weight-Sharing Decoder ───┐
   │                               │
   │  [Shared Block 1]    7→14     │
   │       ↓                       │
   │  [Seg Block 2] [Enh Block 2]  │  ← task-specific
   │       ↓              ↓        │
   │   batch concat → [Shared 3]   │  14→28→56
   │       ↓                       │
   │  [Seg Block 4] [Enh Block 4]  │  ← task-specific
   │       ↓              ↓        │
   │   batch concat → [Shared 5]   │  56→112→224
   │       ↓              ↓        │
   └───────┼──────────────┼────────┘
           ↓              ↓
      81-class logits  RGB [0,1]
```

**Key Components:**
- **Encoder**: ResNet50 with multi-scale feature extraction
- **UpProjection**: Learnable 2× upsampling with asymmetric convolutions
- **Shared Blocks** (1, 3, 5): Process both tasks via batch-concat trick
- **Task-Specific Blocks** (2, 4): Separate weights for seg vs enh
- **Segmentation Head**: 81-class logits (COCO + background)
- **Enhancement Head**: RGB image with Sigmoid activation

## Training Details

### Loss Function

Combined multi-task loss:
```
Total Loss = SegmentationLoss + EnhancementLoss

SegmentationLoss = 0.5 × CrossEntropy(dark) + 0.5 × CrossEntropy(normal)
EnhancementLoss  = 1.0 × (0.84×SSIM + 0.16×L1)(dark) + 0.2 × (0.84×SSIM + 0.16×L1)(normal)

Epoch Loss (early stopping) = (seg_dark + enh_dark) + 0.1 × (seg_normal + enh_normal)
```

### Optimizer

- **Backbone LR**: 1e-6 (pretrained ResNet50 layers, excluding fc)
- **Decoder + FC LR**: 1e-4 (decoders + re-initialized encoder fc layer)
- **Optimizer**: AdamW with weight decay 1e-3
- **Scheduler**: Cosine annealing

### Training Tricks

- Gradient accumulation (8 steps) for effective batch size 256
- Mixed precision (AMP) for ~30% speedup
- Weight-sharing batch-concat trick for efficient dual-task processing
- Adaptive gradient clipping on backbone params based on epoch
- Early stopping with patience=100
- Full checkpoint resume (optimizer, scheduler, scaler states)

For more details, see [TRAINING.md](docs/TRAINING.md)

## Project Structure

```
lowlight-multitask-unet/
├── config/
│   ├── __init__.py           # Config loader (YAML)
│   └── config.yaml           # Training configuration
├── models/
│   ├── __init__.py           # CombinedUNetModel (weight-sharing decoder)
│   ├── encoder.py            # ResNet50 encoder
│   └── decoder.py            # UpProjection block
├── datasets/
│   ├── __init__.py           # Dataset class + dataloader factory
│   └── coco_to_masks.py      # COCO annotation → mask converter
├── losses/
│   └── __init__.py           # Multi-task loss + adaptive grad clipping
├── train_utils/
│   └── __init__.py           # Logging, checkpointing, seeding
├── tests/
│   ├── test_models.py        # Model architecture tests
│   └── test_dataset.py       # Dataset loading tests
├── scripts/
│   └── prepare_dataset.py    # Dataset verification + preprocessing
├── docs/
│   ├── ARCHITECTURE.md       # Model architecture details
│   ├── TRAINING.md           # Training guide
│   └── DATASET.md            # Dataset preparation guide
├── checkpoints/
│   └── ll_encoder_multi_task(299).pt  # Pretrained weights
├── train.py                  # Main training script
├── inference.py              # Inference / prediction script
├── requirements.txt          # Dependencies
├── pyproject.toml            # Modern Python packaging
├── setup.py                  # Package installation
└── README.md
```

## Usage Examples

### Training from scratch
```bash
python train.py
```

### Resume training
```bash
python train.py --resume checkpoints/checkpoint_epoch_0500.pt
```

### Inference on single image
```bash
python inference.py \
  --checkpoint "checkpoints/ll_encoder_multi_task(299).pt" \
  --image dark_image.jpg \
  --save_enhanced \
  --save_mask
```

### Programmatic usage
```python
from inference import Predictor

predictor = Predictor("checkpoints/ll_encoder_multi_task(299).pt")
result = predictor.predict("dark_image.jpg")

# result['enhanced_image']     → (3, 224, 224) tensor in [0, 1]
# result['segmentation_mask']  → (224, 224) class indices
# result['segmentation_prob']  → (81, 224, 224) probabilities
```

## Testing

Run unit tests:
```bash
python -m pytest tests/ -v
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) file

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add feature'`)
4. Push branch (`git push origin feature/improvement`)
5. Open pull request

## Acknowledgments

- UpProjection block from Laina et al., ["Deeper Depth Prediction with Fully Convolutional Residual Networks"](https://arxiv.org/abs/1606.00373) (3DV 2016)
- ResNet50 architecture from [torchvision](https://pytorch.org/vision/)
- Dataset darkening from [lowlight-synthesis](https://github.com/tanishk-ou/lowlight-synthesis)

## Citation

If you use this code or components such as the UpProjection block or multi-task learning, please cite:

```bibtex
@inproceedings{laina2016deeper,
    title={Deeper depth prediction with fully convolutional residual networks},
    author={Laina, Iro and Rupprecht, Christian and Belagiannis, Vasileios and Tombari, Federico and Navab, Nassir},
    booktitle={3D Vision (3DV), 2016 Fourth International Conference on},
    pages={239--248},
    year={2016},
    organization={IEEE}
}

@article{ruder2017overview,
    title={An Overview of Multi-Task Learning in Deep Neural Networks},
    author={Ruder, Sebastian},
    journal={arXiv preprint arXiv:1706.05098},
    year={2017}
}
```
