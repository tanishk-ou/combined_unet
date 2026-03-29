# Training Guide

## Training Overview

This guide covers everything needed to train the Low-Light Multi-Task UNet model from scratch or resume from checkpoint.

## Environment Setup

### GPU Requirements

**Recommended:**
- GPU: NVIDIA with 24GB+ VRAM (e.g., RTX 3090, A5000)
- RAM: 32GB+ system memory
- Storage: 500GB+ for dataset + checkpoints

**Minimum:**
- GPU: 12GB VRAM (with smaller batch size)
- RAM: 16GB
- Storage: 250GB

### CUDA Setup

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Set default device (in code or config)
export DEVICE=cuda:0  # or cuda:1 if multiple GPUs
```

## Configuration

### Basic Configuration

Edit `config/config.yaml`:

```yaml
# Dataset paths
dataset:
  dark_path: "/mnt/data/coco_final_dark"
  normal_path: "/mnt/data/coco_original"
  segmentation_path: "/mnt/data/coco_semantic_masks"
  input_size: 224
  num_workers: 8
  prefetch_factor: 2

# Training hyperparameters
training:
  batch_size: 32
  epochs: 1000
  starting_epoch: 0
  accumulation_steps: 8

# Device settings
device: "cuda:0"
mixed_precision: true
```

### Learning Rate Configuration

```yaml
optimizer:
  encoder_lr: 1.0e-6      # Pretrained ResNet50 - minimal tuning
  decoder_lr: 1.0e-4      # New decoders - aggressive learning
  weight_decay: 1.0e-3    # L2 regularization
```

**Why different learning rates?**
- **Backbone (1e-6)**: Pretrained ResNet layers (excluding fc). Small LR prevents catastrophic forgetting
- **Decoder + FC (1e-4)**: Randomly initialized decoders + re-initialized encoder fc layer. Needs higher LR
- **Weight decay (1e-3)**: Prevents overfitting and large weight explosion

### Loss Weight Configuration

```yaml
losses:
  # Enhancement loss components
  ssim_weight: 0.84       # Structural similarity (0.84 + 0.16 = 1.0)
  mae_weight: 0.16        # Pixel-wise L1 distance

  # Segmentation balance
  seg_dark_weight: 0.5    # Low-light segmentation
  seg_normal_weight: 0.5  # Normal-light segmentation

  # Task balance
  enh_dark_weight: 1.0    # Enhancement loss weight
  enh_normal_weight: 0.2  # Regularization on normal images
```

**Interpretation:**
- Higher SSIM weight → Focus on structural similarity
- Higher MAE weight → Focus on color accuracy
- Higher enhancement weight → Prioritize image quality
- Regularization terms prevent mode collapse to one task

### Early Stopping Configuration

```yaml
early_stopping:
  patience: 100           # Stop if no improvement for 100 epochs
  metric: "total_loss"    # Monitor this metric
```

## Training Process

### Starting Fresh

```bash
# Basic training
python train.py --config config/config.yaml

# With custom config
python train.py --config config/my_config.yaml

# Monitor logs
tail -f logs/training.log
```

**Output:**
```
2024-03-27 10:00:00 - INFO - Epoch 0: Total=1.2345, Seg=0.5432, Enh=0.6913, No_improvement=0/100
2024-03-27 10:05:00 - INFO - Epoch 1: Total=1.1823, Seg=0.5123, Enh=0.6700, No_improvement=0/100
```

### Resuming from Checkpoint

```bash
python train.py \
  --config config/config.yaml \
  --resume checkpoints/checkpoint_epoch_0500.pt
```

**Notes:**
- Automatically resumes from the specified epoch
- Best loss is loaded from checkpoint
- Optimizer, scheduler, and scaler states are fully restored
- Learning rate schedule continues seamlessly

### Monitoring Training

**Real-time monitoring:**
```bash
# Watch loss progression
tail -f logs/training.log

# Check checkpoint directory
ls -lh checkpoints/

# Monitor GPU usage
nvidia-smi -l 1  # Refresh every 1 second
```

**Expected metrics:**
```
Epoch 0:   Total=1.5, Seg=0.8, Enh=0.7
Epoch 100: Total=0.8, Seg=0.4, Enh=0.4
Epoch 500: Total=0.5, Seg=0.2, Enh=0.3
Epoch 900: Total=0.4, Seg=0.15, Enh=0.25
```

## Hyperparameter Tuning

### Batch Size Tuning

**If OOM (out of memory):**
```yaml
training:
  batch_size: 16  # Reduce from 32
  accumulation_steps: 16  # Increase to maintain effective batch=256
```

**If wanting faster training:**
```yaml
training:
  batch_size: 64  # Increase (requires more VRAM)
  accumulation_steps: 4  # Reduce effective batch
```

### Learning Rate Tuning

**If training unstable (loss spikes):**
```yaml
optimizer:
  encoder_lr: 5.0e-7     # Reduce by 2x
  decoder_lr: 5.0e-5     # Reduce by 2x
  weight_decay: 5.0e-4   # Reduce regularization
```

**If training too slow (loss plateaus):**
```yaml
optimizer:
  decoder_lr: 2.0e-4     # Increase by 2x
  weight_decay: 2.0e-3   # Increase regularization
```

**Learning rate schedule tuning:**
```yaml
scheduler:
  T_max: 1000          # Total epochs
  eta_min: 1.0e-10     # Minimum LR at end
```

### Loss Weight Tuning

**If segmentation is poor but enhancement is good:**
```yaml
losses:
  seg_dark_weight: 0.7   # Increase dark seg weight
  seg_normal_weight: 0.7 # Increase normal seg weight
```

**If enhancement is poor but segmentation is good:**
```yaml
losses:
  enh_dark_weight: 2.0     # Double enhancement weight
  ssim_weight: 0.9         # Increase structure focus
```

### Gradient Clipping

The model uses **adaptive gradient clipping** that increases throughout training:

```python
# Early epochs: loose clipping (epoch 0-100)
# - Allows larger gradients, more exploration

# Mid epochs: moderate clipping (epoch 400-600)
# - Prevents divergence, stable training

# Late epochs: tight clipping (epoch 800+)
# - Fine-tuning, prevent wild oscillations
```

To disable:
```yaml
gradient_clipping:
  enabled: false
```

## Performance Optimization

### Mixed Precision Training

Already enabled by default. Provides:
- **30-50% speedup**
- Minimal accuracy loss
- Better GPU memory utilization

To disable (if unstable):
```yaml
mixed_precision: false
```

### Data Loading Optimization

```yaml
dataset:
  num_workers: 8          # Parallel data loading threads
  prefetch_factor: 2      # Prefetch 2 batches ahead
  pin_memory: true        # Pin memory for GPU transfer (auto)
```

**Tuning:**
- Increase `num_workers` if CPU is idle (check `nvidia-smi`)
- Reduce if CPU usage is 100% and disk I/O is bottleneck

### Distributed Training (Multi-GPU)

For multiple GPUs, currently recommended approach:

```bash
# Use PyTorch's DistributedDataParallel
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  train.py --config config/config.yaml
```

*(Simple version in main script to be extended)*

## Evaluation During Training

### Built-in Validation

Checkpoint saves include metrics:
```python
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'scaler_state_dict': scaler.state_dict(),
    'metrics': {
        'epoch_loss': loss,
        'seg_dark_loss': seg_loss,
        'enh_dark_loss': enh_loss,
        'best_loss': best_loss
    }
}
```

### Post-Training Evaluation

Create `evaluate.py`:
```python
import torch
from inference import Predictor
from datasets import create_dataloader

predictor = Predictor("checkpoints/best_model.pt")

# Load validation set
dataset, dataloader = create_dataloader(...)

# Compute metrics
psnr_scores = []
ssim_scores = []

for batch in dataloader:
    low_light, normal_light = batch[0], batch[1]
    result = predictor.predict(low_light)

    # Compute PSNR, SSIM vs normal_light
    psnr = compute_psnr(result['enhanced'], normal_light)
    ssim = compute_ssim(result['enhanced'], normal_light)

    psnr_scores.append(psnr)
    ssim_scores.append(ssim)

print(f"Average PSNR: {np.mean(psnr_scores):.2f}")
print(f"Average SSIM: {np.mean(ssim_scores):.4f}")
```

## Troubleshooting

### Issue: Loss goes to NaN

**Causes:**
- Learning rate too high
- Gradient explosion
- Numerical instability

**Solutions:**
```yaml
optimizer:
  encoder_lr: 5.0e-7     # Reduce significantly
  decoder_lr: 5.0e-5
gradient_clipping:
  enabled: true           # Ensure clipping is on
```

### Issue: Loss plateaus

**Causes:**
- Learning rate too low
- Stale features
- Model capacity too small

**Solutions:**
```yaml
optimizer:
  decoder_lr: 2.0e-4     # Increase LR
scheduler:
  eta_min: 1.0e-8        # Allow lower LRs later
```

### Issue: Segmentation poor, enhancement good

**Causes:**
- Enhancement task dominates
- Segmentation head underpowered
- Imbalanced loss weights

**Solutions:**
```yaml
losses:
  enh_dark_weight: 0.8    # Reduce enhancement
  seg_dark_weight: 0.7    # Increase seg weight
```

### Issue: Training too slow

**Causes:**
- Data loading bottleneck
- GPU underutilized
- Learning rate schedule too conservative

**Solutions:**
1. Increase `num_workers`
2. Check `nvidia-smi` - should be near 100% GPU utilization
3. Increase `batch_size` if VRAM available

### Issue: CUDA out of memory

**Solutions:**
```yaml
training:
  batch_size: 16         # Reduce batch size
  accumulation_steps: 16 # Increase accumulation
mixed_precision: true   # Ensure mixed precision on
```

Or use gradient checkpointing (check PyTorch docs).

## Training Tips

1. **Start with small config to debug:**
   ```yaml
   training:
     epochs: 10
     batch_size: 4
   dataset:
     num_workers: 0
   ```

2. **Monitor early epochs carefully:**
   - Loss should decrease smoothly
   - If NaN appears, restart with lower LR

3. **Checkpoint frequently:**
   ```yaml
   checkpoint:
     save_frequency: 10  # Save every 10 epochs
     keep_last_k: 5      # Keep last 5 checkpoints
   ```

4. **Use tensorboard (optional):**
   ```bash
   tensorboard --logdir logs/
   ```

5. **Profile training:**
   ```bash
   python -m cProfile -s cumulative train.py > profile.txt
   ```

## Expected Training Time

| Batch | Epochs | Time | GPU |
|-------|--------|------|-----|
| 32 | 1000 | ~72 hours | RTX 3090 |
| 32 | 1000 | ~120 hours | A100 (v100-like) |
| 16 | 1000 | ~140 hours | RTX 3090 |

*Times are approximate and depend on data, dataset size, hardware.*

## Saving Model for Production

After training:

```bash
# Export best model
cp checkpoints/best_model.pt production/model.pt

# Export with metadata
python -c "
import torch
model = torch.load('checkpoints/best_model.pt')
metadata = {
    'architecture': 'CombinedUNetModel',
    'encoder': 'ResNet50',
    'decoder': 'Weight-sharing (shared blocks 1,3,5 + task-specific 2,4)',
    'input_size': 224,
    'num_classes': 81,
}
torch.save({'model': model, 'metadata': metadata}, 'production/model_with_meta.pt')
"
```

Convert to ONNX (optional):
```bash
python scripts/convert_onnx.py \
  --checkpoint checkpoints/best_model.pt \
  --output production/model.onnx
```

---

For more details on fine-tuning and advanced training, see the main repository issues and discussions.
