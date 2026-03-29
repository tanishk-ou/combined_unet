# Architecture Documentation

## Model Overview

The Low-Light Multi-Task UNet combines a shared ResNet50 encoder with a **weight-sharing dual decoder** to perform simultaneous image enhancement and semantic segmentation on low-light images.

```
Input (B, 3, 224, 224)
        ↓
   [ResNet50 Encoder]
        ↓
   Feature Maps at 5 scales
   {conv1, layer1, layer2, layer3, layer4, features}
        ↓
   [Weight-Sharing Decoder]
        ↓
   ┌────┴────┐
   ↓         ↓
(B, 81, 224, 224)    (B, 3, 224, 224)
 class logits          RGB (sigmoid)
```

## Encoder: ResNet50

### Architecture

The encoder is a ResNet50 pretrained on ImageNet that extracts multi-scale features. The `conv1` output is captured **before** BatchNorm/ReLU/MaxPool to preserve maximum spatial detail for skip connections.

**Layers and Feature Maps:**

| Layer | Output Shape | Channels | Notes |
|-------|-------------|----------|-------|
| Input | (B, 3, H, W) | 3 | 224×224 |
| Conv1 | (B, 64, H/2, W/2) | 64 | Before BN/ReLU/MaxPool |
| Layer1 | (B, 256, H/4, W/4) | 256 | 3 Bottleneck blocks (after MaxPool) |
| Layer2 | (B, 512, H/8, W/8) | 512 | 4 Bottleneck blocks, stride=2 |
| Layer3 | (B, 1024, H/16, W/16) | 1024 | 6 Bottleneck blocks, stride=2 |
| Layer4 | (B, 2048, H/32, W/32) | 2048 | 3 Bottleneck blocks, stride=2 |
| FC | (B, 2048) | 2048 | Global average pool + re-initialized Linear |

**For 224×224 input:**

| Layer | Output Shape |
|-------|-------------|
| Conv1 | (B, 64, 112, 112) |
| Layer1 | (B, 256, 56, 56) |
| Layer2 | (B, 512, 28, 28) |
| Layer3 | (B, 1024, 14, 14) |
| Layer4 | (B, 2048, 7, 7) |
| FC | (B, 2048) |

## Decoder: Weight-Sharing UNet

### Key Innovation: Partial Weight Sharing

The decoder uses a **partial weight-sharing** strategy between segmentation and enhancement tasks:

- **Shared blocks** (1, 3, 5): Process both tasks simultaneously, learning task-agnostic spatial features
- **Task-specific blocks** (2, 4): Separate weights for seg and enh, learning task-specific features

This design balances parameter efficiency (shared blocks reduce total params) with task specialization (dedicated blocks allow divergent feature learning).

### Batch-Dimension Trick

To process both tasks through shared blocks efficiently, the model uses a **batch concatenation trick**:

```python
# Merge tasks along batch dimension
out = torch.cat([out_seg, out_enh], dim=0)  # (B, C, H, W) → (2B, C, H, W)

# Process through shared block (single forward pass for both tasks)
out = shared_block(out)  # (2B, C_out, 2H, 2W)

# Split back to task-specific outputs
out_seg, out_enh = out.chunk(2, dim=0)  # each (B, C_out, 2H, 2W)
```

This is more memory-efficient than running two separate forward passes, and ensures shared blocks see gradients from both tasks.

### UpProjection Block (Learnable Upsampling)

Each decoder block uses **UpProjection** for 2× spatial upsampling with learnable asymmetric convolutions:

```
Input: (B, C_in, H, W)
  ↓
  ├→ Conv(3,3): full kernel        → (B, C_out, H, W)
  ├→ Conv(2,3): missing last row   → pad → (B, C_out, H, W)
  ├→ Conv(3,2): missing last col   → pad → (B, C_out, H, W)
  └→ Conv(2,2): missing corner     → pad → (B, C_out, H, W)
  ↓
Interleave into 2× grid:
  Out[0::2, 0::2] = a   Out[0::2, 1::2] = b
  Out[1::2, 0::2] = c   Out[1::2, 1::2] = d
  ↓
Residual: out += Conv3×3(LeakyReLU(out))
  ↓
Dropout → Conv1×1(LeakyReLU) → InstanceNorm
  ↓
Output: (B, C_out, 2H, 2W)
```

- **LeakyReLU slope**: 0.1
- **Shared blocks**: dropout=0.5
- **Task-specific blocks**: no dropout

### Decoder Flow (Full)

```
Encoder Features                          Decoder Processing
─────────────────                          ──────────────────

layer4: (B, 2048, 7, 7)
features: (B, 2048)        → Concat       → (B, 4096, 7, 7)
                            → SHARED Block1 → (B, 1024, 14, 14)

layer3: (B, 1024, 14, 14)  → Skip concat  → (B, 2048, 14, 14)
                            → SEG Block2    → (B, 512, 28, 28)  ← task-specific
                            → ENH Block2    → (B, 512, 28, 28)  ← task-specific

                            → Batch concat  → (2B, 512, 28, 28)
layer2: (B, 512, 28, 28)   → Skip (×2)    → (2B, 1024, 28, 28)
                            → SHARED Block3 → (2B, 256, 56, 56)

layer1: (B, 256, 56, 56)   → Skip (×2)    → (2B, 512, 56, 56)
                            → Batch split   → seg: (B, 512, 56, 56)
                                              enh: (B, 512, 56, 56)

                            → SEG Block4    → (B, 64, 112, 112) ← task-specific
                            → ENH Block4    → (B, 64, 112, 112) ← task-specific

                            → Batch concat  → (2B, 64, 112, 112)
conv1: (B, 64, 112, 112)   → Skip (×2)    → (2B, 128, 112, 112)
                            → SHARED Block5 → (2B, 32, 224, 224)

                            → Batch split   → seg: (B, 32, 224, 224)
                                              enh: (B, 32, 224, 224)

                            → Conv(32→81)   → (B, 81, 224, 224) [seg logits]
                            → Conv(32→3)
                              + Sigmoid     → (B, 3, 224, 224)  [enhanced RGB]
```

### Block Summary

| Block | Type | In Channels | Out Channels | Dropout | Spatial |
|-------|------|-------------|-------------|---------|---------|
| Block 1 | Shared | 4096 | 1024 | 0.5 | 7→14 |
| Block 2 | Task-specific (×2) | 2048 | 512 | 0.0 | 14→28 |
| Block 3 | Shared | 1024 | 256 | 0.5 | 28→56 |
| Block 4 | Task-specific (×2) | 512 | 64 | 0.0 | 56→112 |
| Block 5 | Shared | 128 | 32 | 0.5 | 112→224 |

## Loss Functions

### Multi-Task Loss Formulation

```
Total Loss = SegmentationLoss + EnhancementLoss

SegmentationLoss = 0.5 × CE(seg_dark, masks) + 0.5 × CE(seg_normal, masks)

EnhancementLoss = 1.0 × L_enh_dark + 0.2 × L_enh_normal

where:
  L_enh_dark = 0.84 × (1 - SSIM(enh_dark, normal)) + 0.16 × L1(enh_dark, normal)
  L_enh_normal = 0.84 × (1 - SSIM(enh_normal, normal)) + 0.16 × L1(enh_normal, normal)

Epoch Loss (for early stopping) = (seg_dark + enh_dark) + 0.1 × (seg_normal + enh_normal)
```

### Loss Component Breakdown

| Loss | Weight | Purpose |
|------|--------|---------|
| Cross-Entropy (dark seg) | 0.5 | Primary segmentation on low-light |
| Cross-Entropy (normal seg) | 0.5 | Secondary segmentation (regularization) |
| SSIM (enhancement) | 0.84 | Structural similarity between enhanced and normal |
| L1 (enhancement) | 0.16 | Pixel-wise color accuracy |
| Epoch-level normal weight | 0.1 | Early stopping weights normal image losses lower |

## Training Configuration

### Optimizer Strategy

**Differential Learning Rates:**
```
Backbone (ResNet50 pretrained layers, excluding fc):
  - Learning rate: 1e-6
  - Reason: Pretrained on ImageNet, minimal finetuning needed
  - Gradient clipping applied to these parameters

Decoders + Encoder FC (newly initialized layers):
  - Learning rate: 1e-4
  - Reason: Randomly initialized, needs more aggressive learning
  - Includes encoder.base.fc (re-initialized Linear 2048→2048)
  - Includes all shared + task-specific decoder blocks

Both:
  - Optimizer: AdamW
  - Weight decay: 1e-3
  - Scheduler: Cosine annealing (T_max=1000, eta_min=1e-10)
```

### Gradient Accumulation

Effective batch size = batch_size × accumulation_steps = 32 × 8 = **256**

Note: With the batch-concat trick, shared blocks see effective batch of 2×32=64 per step (both tasks), further improving gradient statistics.

### Gradient Clipping

**Adaptive norm per epoch (backbone only):**
```python
def get_clip_norm(epoch):
    x = max(0.0, min(1000.0, float(epoch)))
    log_part = log1p(x / 40.0)
    tail_boost = (x / 1000.0) ** 3
    return 0.85 * log_part + 2.8 * tail_boost
```

### Mixed Precision Training

Uses `torch.amp.autocast` for FP16 computations:
- 30-50% speedup
- GradScaler handles gradient scaling

## Key Hyperparameters

| Param | Value | Impact |
|-------|-------|--------|
| Input size | 224 | ResNet50 standard; COCO mask resolution |
| Batch size | 32 | Memory/convergence trade-off |
| Accumulation steps | 8 | Effective batch=256 |
| Backbone LR | 1e-6 | Minimal pretrained weight changes |
| Decoder + FC LR | 1e-4 | Aggressive learning for new weights |
| Weight decay | 1e-3 | L2 regularization |
| Shared block dropout | 0.5 | Regularize shared representations |
| Task-specific dropout | 0.0 | Allow task-specific specialization |
| SSIM weight | 0.84 | Favor structural similarity |
| MAE weight | 0.16 | Fine detail fidelity |

## References

- **ResNet**: He et al., "Deep Residual Learning for Image Recognition" (2015)
- **UNet**: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015)
- **UpProjection**: Laina et al., "Deeper Depth Prediction with Fully Convolutional Residual Networks" (2016)
- **Multi-Task Learning**: Ruder, "An Overview of Multi-Task Learning in Deep Neural Networks" (2017)
