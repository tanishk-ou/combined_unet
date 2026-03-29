# Downstream: ELLAR Action Recognition

## Overview

This document describes how the multi-task UNet encoder, pretrained on synthetically darkened COCO images, is used as a feature extractor for video-based human action recognition on the **ELLAR** benchmark.

### Key Result

A spatial encoder trained exclusively on synthetic dark images **beats the ELLAR SOTA (DGAM)** across all subsets — despite using no video backbone, no Kinetics pretraining, and no gamma enhancement:

| Subset                    | Our Encoder (Top-1) | Our Encoder (Top-5) | DGAM (Top-1) | Improvement |
|--------------------------|---------------------|---------------------|---------------|-------------|
| Full Dataset             | **56.62%**          | 81.43%              | 38.42%        | +18.20%     |
| Low-Light (LL)           | **88.11%**          | 99.20%              | 58.39%        | +29.72%     |
| Extreme Low-Light (ELL)  | **23.19%**          | 62.57%              | 14.61%        | +8.58%      |

---

## ELLAR Dataset

**ELLAR** (Extremely Low-Light condition Action Recognition) is a benchmark introduced at **ACCV 2024** by Ha et al. for evaluating action recognition in dark environments.

- **Paper**: [ELLAR: An Action Recognition Dataset for Extremely Low-Light Conditions with Dual Gamma Adaptive Modulation](https://openaccess.thecvf.com/content/ACCV2024/html/Ha_ELLAR_An_Action_Recognition_Dataset_for_Extremely_Low-Light_Conditions_with_ACCV_2024_paper.html)
- **GitHub**: [knu-vis/ELLAR](https://github.com/knu-vis/ELLAR)

### Dataset Details

| Property | Value |
|----------|-------|
| Total videos | 12,000+ |
| Action classes | 12 (walking, running, stretching, etc.) |
| Video length | ~3–4 seconds each, AVI format |
| Actors | 5 actors, 17 clothing colors |
| Cameras | Brio-4K, Logi-C920, Arducam-B0200 |

### Subsets

| Subset | Conditions | Locations |
|--------|-----------|-----------|
| **Low-Light (LL)** | Outdoor low-light | 3 outdoor locations |
| **Extreme Low-Light (ELL)** | Indoor, near-total darkness | 2 indoor settings |

---

## Pipeline

```
Step 1: Pretrain Multi-Task UNet (this repo)
    - Train on synthetically darkened COCO images
    - Encoder learns robust low-light spatial features
    - 800 epochs, SSIM + L1 + CrossEntropy loss
    - Training log: logs/unet_pretraining.log
                    ↓
Step 2: Extract ResNet50 Encoder
    ─ Save encoder backbone weights (resnet_state)
    ─ Re-initialized fc layer (2048 → 2048) included
                    ↓
Step 3: Build Video Classifier
    ─ ResNet50 backbone (from Step 2)
    ─ Temporal attention aggregation (learned)
    ─ Linear classification head (12 classes)
                    ↓
Step 4: Fine-tune on ELLAR
    ─ 32 frames per clip, 224×224 resolution
    ─ Linear head trained for ~500+ epochs
    ─ Backbone fine-tuned end-to-end
```

---

## Video Classifier Architecture

```
Input: Video clip (B, 32, 3, 224, 224)
         ↓
    Reshape to (B×32, 3, 224, 224)
         ↓
    ResNet50 Backbone
    (pretrained from multi-task UNet encoder)
         ↓
    Per-frame features (B×32, 2048)
         ↓
    Reshape to (B, 32, 2048)
         ↓
    Temporal Attention Pooling:
    ┌─────────────────────────────┐
    │  Linear(2048, 256) → ReLU  │
    │  Linear(256, 1) → Softmax  │
    │  Weighted sum over T       │
    └─────────────────────────────┘
         ↓
    Clip representation (B, 2048)
         ↓
    Linear(2048, 12)
         ↓
    Action class logits (B, 12)
```

The model is implemented in [`downstream/video_classifier.py`](../downstream/video_classifier.py).

---

## Aggregation Method Comparison

Both mean pooling and learned attention were evaluated. Attention aggregation consistently outperforms mean pooling:

| Aggregation | Best Epoch | Full Top-1 | Full Top-5 | ELL Top-1 | ELL Top-5 | LL Top-1 | LL Top-5 |
|------------|------------|-----------|-----------|----------|----------|---------|---------|
| **Attention** | 505 | **56.62%** | **81.43%** | **23.19%** | **62.57%** | **88.11%** | 99.20% |
| Mean | 257 | 55.25% | 80.48% | 22.93% | 60.36% | 85.70% | **99.44%** |

### Key Observations

- **Attention aggregation gains +1.37% Full Top-1** over mean pooling
- **LL subset sees the largest absolute gain** (+2.41% Top-1), suggesting learned attention better handles temporal dynamics in low-light outdoor video
- **ELL improvements are smaller** (+0.26% Top-1), as extreme darkness limits the spatial signal regardless of temporal strategy
- **Mean pooling slightly edges attention on LL Top-5** (99.44% vs 99.20%), indicating near-saturated performance on LL for both methods

---

## Training Details

### Attention Aggregation Run (Best)

| Parameter | Value |
|-----------|-------|
| Encoder | ResNet50 from `ll_encoder_multi_task(299).pt` |
| Aggregation | Learned attention (Linear → ReLU → Linear → Softmax) |
| Head | Linear (2048 → 12) |
| Clip length | 32 frames |
| Frame size | 224 × 224 |
| Total epochs | 606 |
| Best epoch | 505 (val acc 56.66%) |
| Training duration | ~6 days (Nov 24–30, 2025) |
| Training log | [`logs/ellar_training_attention.log`](../logs/ellar_training_attention.log) |

### Mean Aggregation Run

| Parameter | Value |
|-----------|-------|
| Aggregation | Mean pooling over T frames |
| Total epochs | 358 |
| Best epoch | 257 (val acc 54.70%) |
| Training duration | ~3 days (Nov 21–24, 2025) |
| Training log | [`logs/ellar_training_mean.log`](../logs/ellar_training_mean.log) |

---

## Why This Works

### Our Approach vs DGAM

| Aspect | Our Approach | DGAM (SOTA) |
|--------|-------------|-------------|
| **Backbone** | ResNet50 (spatial only) | Video Swin Transformer (spatio-temporal) |
| **Pretraining** | Synthetically darkened COCO (this repo) | Kinetics-400 (100K+ labeled videos) |
| **Enhancement** | None — encoder learns dark features directly | Dual Gamma Adaptive Modulation |
| **Temporal** | Learned attention pooling (3 layers) | Built into Video Swin architecture |
| **Parameters** | ~25M (ResNet50) + minimal head | ~88M (Swin-B) + DGAM modules |

The key insight is that multi-task pretraining on synthetic low-light data with complementary objectives (enhancement + segmentation) forces the encoder to learn **robust, transferable dark-scene representations** that generalize to real low-light video, outperforming domain-specific architectures pretrained on well-lit video data.

---

## Pretrained Weights

| Checkpoint | Size | Description |
|-----------|------|-------------|
| `checkpoints/ll_encoder_multi_task(299).pt` | ~840 MB | Full multi-task UNet (encoder + decoders) |
| `checkpoints/ellar/best_classifier_linear_attention.pt` | ~113 MB | Trained video classifier (backbone + attention + head) |

### Loading the Classifier

```python
from downstream import ResNetVideoClassifier
from downstream.evaluate import load_classifier

# Load trained classifier for inference
model = load_classifier(
    "checkpoints/ellar/best_classifier_linear_attention.pt",
    num_classes=12,
    aggregation="attention",
    head_type="linear",
    device="cuda:0"
)

# Or build from encoder for training
model = ResNetVideoClassifier(num_classes=12, aggregation="attention")
model.load_encoder_weights("checkpoints/ll_encoder_multi_task(299).pt")
```

### CLI Usage

```bash
# Inference with pretrained classifier
python -m downstream.evaluate \
    --checkpoint checkpoints/ellar/best_classifier_linear_attention.pt \
    --data-dir /path/to/ELLAR

# Build from encoder for training
python -m downstream.evaluate \
    --encoder-checkpoint "checkpoints/ll_encoder_multi_task(299).pt" \
    --data-dir /path/to/ELLAR \
    --train
```

---

## Citation

If you use this downstream evaluation or the ELLAR dataset, please cite:

```bibtex
@InProceedings{Ha_2024_ACCV,
    author    = {Ha, Minse and Bae, Wan-Gi and Bae, Geunyoung and Lee, Jong Taek},
    title     = {ELLAR: An Action Recognition Dataset for Extremely Low-Light
                 Conditions with Dual Gamma Adaptive Modulation},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2024},
    pages     = {800-817}
}
```
