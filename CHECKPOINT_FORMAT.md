# Checkpoint Format Documentation

This document explains how checkpoints are saved and loaded in ContourDiff for resuming training from any point.

## Overview

ContourDiff supports two types of checkpoint formats:

1. **Complete Training Checkpoints** (`.pth` format) - For resuming training
2. **Pipeline Checkpoints** (`.safetensors` format) - For inference only

---

## 1. Complete Training Checkpoints (.pth)

### Purpose
Complete training checkpoints save **all training state** needed to resume training from exactly where you left off, including:
- Model weights
- Optimizer state (momentum, velocity, etc.)
- Learning rate scheduler state
- Training progress (epoch, step)
- Random number generator states (for reproducibility)
- Configuration parameters

### File Format
PyTorch native format (`.pth` or `.pt`) using `torch.save()` and `torch.load()`

### File Structure
```python
checkpoint = {
    'epoch': int,                      # Current epoch number (0-indexed)
    'global_step': int,                # Total training steps across all epochs
    'model_state_dict': OrderedDict,   # Model weights and biases
    'optimizer_state_dict': dict,      # Optimizer state (momentum, etc.)
    'lr_scheduler_state_dict': dict,   # LR scheduler internal state
    'noise_scheduler_config': dict,    # Diffusion scheduler configuration
    'config': dict,                    # Training configuration parameters
    'rng_state': torch.Tensor,         # PyTorch RNG state
    'cuda_rng_state': list,            # CUDA RNG states (if GPU used)
    'best_loss': float                 # Optional: Best validation loss
}
```

### Storage Location
```
output_dir/
├── checkpoint_latest.pth              # Latest checkpoint (if --overwrite)
├── checkpoint_epoch_20.pth            # Epoch-specific checkpoints
├── checkpoint_epoch_40.pth
└── ...
```

### File Size
Typically **500MB - 2GB** depending on:
- Model architecture size
- Optimizer state complexity (AdamW stores 2x parameters for momentum/velocity)
- Number of model parameters

---

## 2. Pipeline Checkpoints (.safetensors)

### Purpose
Pipeline checkpoints save **model weights only** in Hugging Face Diffusers format for:
- Inference/translation
- Sharing models
- Deployment

### File Format
SafeTensors format - a safe, fast serialization format for tensors developed by Hugging Face

### Directory Structure
```
output_dir/
├── model/                             # Latest model (if --overwrite)
│   ├── unet/
│   │   ├── config.json               # UNet architecture config
│   │   └── diffusion_pytorch_model.safetensors  # Model weights
│   └── scheduler/
│       └── scheduler_config.json     # Scheduler config
├── model_epoch_20/                   # Epoch-specific models
│   ├── unet/
│   │   ├── config.json
│   │   └── diffusion_pytorch_model.safetensors
│   └── scheduler/
│       └── scheduler_config.json
└── ...
```

### config.json (UNet)
```json
{
  "sample_size": 256,
  "in_channels": 2,
  "out_channels": 1,
  "layers_per_block": 2,
  "block_out_channels": [128, 128, 256, 256, 512, 512],
  "down_block_types": [...],
  "up_block_types": [...]
}
```

### scheduler_config.json
```json
{
  "num_train_timesteps": 1000,
  "beta_start": 0.0001,
  "beta_end": 0.02,
  "beta_schedule": "linear",
  "trained_betas": null,
  "variance_type": "fixed_small",
  "clip_sample": true
}
```

### File Size
Typically **200MB - 800MB** (only model weights, no optimizer state)

---

## 3. Format Comparison

| Feature | Training Checkpoint (.pth) | Pipeline Checkpoint (.safetensors) |
|---------|----------------------------|-----------------------------------|
| **Purpose** | Resume training | Inference only |
| **Model Weights** | ✓ | ✓ |
| **Optimizer State** | ✓ | ✗ |
| **LR Scheduler State** | ✓ | ✗ |
| **Training Progress** | ✓ | ✗ |
| **RNG States** | ✓ | ✗ |
| **File Size** | Larger (500MB-2GB) | Smaller (200MB-800MB) |
| **Loading Speed** | Slower | Faster |
| **Safety** | Standard PyTorch | SafeTensors (no arbitrary code execution) |
| **Cross-framework** | PyTorch only | Compatible with HF ecosystem |

---

## 4. Usage Examples

### Saving Checkpoints During Training

Training automatically saves both formats:

```bash
python train.py \
  --data_directory ./data \
  --input_domain CT \
  --output_domain MRI \
  --num_epochs 400 \
  --save_model_epochs 20 \
  --output_dir ./checkpoints
```

This creates:
- `checkpoints/checkpoint_epoch_20.pth` - Complete training checkpoint
- `checkpoints/model_epoch_20/` - Pipeline checkpoint for inference

### Resuming Training from Checkpoint

```bash
python train.py \
  --data_directory ./data \
  --input_domain CT \
  --output_domain MRI \
  --num_epochs 400 \
  --resume_from_checkpoint ./checkpoints/checkpoint_epoch_100.pth \
  --output_dir ./checkpoints
```

**What happens when resuming:**
1. ✓ Model weights restored to epoch 100 state
2. ✓ Optimizer momentum/velocity restored
3. ✓ Learning rate scheduler continues from step 100*steps_per_epoch
4. ✓ Training continues from epoch 101
5. ✓ Random number generators restored (reproducible sampling)
6. ✓ Global step counter continues from checkpoint value

### Using Latest Checkpoint (with --overwrite)

```bash
# Train with overwrite (saves to checkpoint_latest.pth)
python train.py \
  --data_directory ./data \
  --input_domain CT \
  --output_domain MRI \
  --num_epochs 400 \
  --save_model_epochs 20 \
  --overwrite \
  --output_dir ./checkpoints

# Resume from latest
python train.py \
  --data_directory ./data \
  --input_domain CT \
  --output_domain MRI \
  --num_epochs 400 \
  --resume_from_checkpoint ./checkpoints/checkpoint_latest.pth \
  --overwrite \
  --output_dir ./checkpoints
```

### Loading for Inference (Pipeline Format)

```bash
python translation_2d.py \
  --data_directory ./data \
  --input_domain CT \
  --output_domain MRI \
  --selected_epoch 100 \
  --output_dir ./checkpoints
```

This loads from `checkpoints/model_epoch_100/unet/` (SafeTensors format)

---

## 5. Advanced Usage

### Manual Checkpoint Saving (in custom scripts)

```python
from train import save_checkpoint

save_checkpoint(
    checkpoint_path="./my_checkpoint.pth",
    epoch=50,
    global_step=10000,
    model=model,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    noise_scheduler=noise_scheduler,
    config=config,
    best_loss=0.0123
)
```

### Manual Checkpoint Loading

```python
from train import load_checkpoint
import torch

# Initialize model, optimizer, etc. first
model = ...
optimizer = ...
lr_scheduler = ...
noise_scheduler = ...

# Load checkpoint
checkpoint, start_epoch, global_step = load_checkpoint(
    checkpoint_path="./my_checkpoint.pth",
    model=model,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    noise_scheduler=noise_scheduler,
    device='cuda'
)

# Access additional info
best_loss = checkpoint.get('best_loss')
saved_config = checkpoint.get('config')

# Resume training
for epoch in range(start_epoch + 1, num_epochs):
    # Training loop...
    pass
```

### Loading Only Model Weights (No Optimizer)

```python
from train import load_checkpoint

# Load only model weights, skip optimizer/scheduler
checkpoint, start_epoch, global_step = load_checkpoint(
    checkpoint_path="./my_checkpoint.pth",
    model=model,
    optimizer=None,  # Skip optimizer loading
    lr_scheduler=None,  # Skip scheduler loading
    device='cuda'
)
```

### Transfer Learning: Load Model, Reset Optimizer

```python
# Load checkpoint
checkpoint, _, _ = load_checkpoint(
    checkpoint_path="./pretrained.pth",
    model=model,
    optimizer=None,  # Don't load old optimizer state
    device='cuda'
)

# Create fresh optimizer with new learning rate
new_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
new_scheduler = get_cosine_schedule_with_warmup(...)

# Start training from scratch with pretrained weights
start_epoch = 0
```

---

## 6. Checkpoint Management Best Practices

### Storage Strategy

**For Long Training (400+ epochs):**
```bash
# Save checkpoints every 20 epochs (default)
--save_model_epochs 20
```
This creates: epoch_20, epoch_40, epoch_60, ..., epoch_400

**For Experiments (Quick Iterations):**
```bash
# Overwrite to save disk space
--overwrite
```
This keeps only: checkpoint_latest.pth, model/

**For Critical Runs:**
```bash
# Frequent checkpoints without overwrite
--save_model_epochs 10
```

### Disk Space Estimates

For a standard UNet2D model with AdamW optimizer:
- **Per complete checkpoint (.pth):** ~800MB
- **Per pipeline checkpoint (.safetensors):** ~300MB
- **400 epochs, save every 20 epochs:** ~22GB total
  - 20 checkpoints × (800MB + 300MB) = 22GB

### Cleanup Old Checkpoints

```bash
# Keep only last 5 checkpoints
ls -t checkpoint_epoch_*.pth | tail -n +6 | xargs rm

# Keep only checkpoints divisible by 100
find . -name "checkpoint_epoch_*.pth" | grep -v -E "(100|200|300|400)\.pth$" | xargs rm
```

---

## 7. Troubleshooting

### Issue: "RuntimeError: CUDA out of memory" when loading

**Solution:** Model is wrapped in DataParallel during training
```python
# The checkpoint functions automatically handle this
# But if loading manually:
if hasattr(model, 'module'):
    model.module.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint['model_state_dict'])
```

### Issue: "KeyError: 'optimizer_state_dict'" when resuming

**Cause:** Trying to resume from old pipeline checkpoint (not training checkpoint)

**Solution:** Use `.pth` checkpoint files, not `.safetensors`
```bash
# Wrong: Using pipeline checkpoint
--resume_from_checkpoint ./output/model_epoch_20/unet/diffusion_pytorch_model.safetensors

# Correct: Using training checkpoint
--resume_from_checkpoint ./output/checkpoint_epoch_20.pth
```

### Issue: Learning rate resets to initial value

**Cause:** Not loading lr_scheduler state

**Solution:** Ensure lr_scheduler is passed to load_checkpoint()
```python
checkpoint, start_epoch, _ = load_checkpoint(
    ...,
    lr_scheduler=lr_scheduler  # Must pass this
)
```

### Issue: Training doesn't resume from correct epoch

**Cause:** Checkpoint saves current epoch, but training should start from next epoch

**Solution:** Already handled automatically:
```python
start_epoch += 1  # Resume from next epoch
for epoch in range(start_epoch, num_epochs):
    ...
```

---

## 8. File Format Technical Details

### PyTorch .pth Format

- **Serialization:** Python pickle protocol
- **Compression:** Optional (gzip)
- **Security:** Can execute arbitrary code (only load trusted checkpoints)
- **Platform:** Cross-platform (same PyTorch version recommended)

### SafeTensors Format

- **Serialization:** Custom binary format with JSON header
- **Compression:** None (fast loading)
- **Security:** Safe (no code execution, only tensor data)
- **Platform:** Cross-platform, cross-framework (PyTorch, TensorFlow, JAX)
- **Structure:**
  ```
  [8-byte header length][JSON header][tensor data]
  ```

### Example SafeTensors Header
```json
{
  "conv_in.weight": {"dtype": "F32", "shape": [128, 2, 3, 3], "data_offsets": [0, 18432]},
  "down_blocks.0.resnets.0.norm1.weight": {"dtype": "F32", "shape": [128], "data_offsets": [18432, 18944]},
  ...
}
```

---

## 9. Migration Guide

### From Old Training (No Resume Support) → New Training

If you have existing checkpoints saved with old code:

1. **Old pipeline checkpoints** → Still work for inference
2. **To enable resume** → Retrain from scratch OR:

```python
# Load old pipeline checkpoint
from diffusers import UNet2DModel
old_model = UNet2DModel.from_pretrained("./old_output/model/unet")

# Initialize new training setup
model = UNet2DModel(...)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
lr_scheduler = get_cosine_schedule_with_warmup(...)

# Transfer weights
model.load_state_dict(old_model.state_dict())

# Save new complete checkpoint
from train import save_checkpoint
save_checkpoint(
    checkpoint_path="./new_checkpoint.pth",
    epoch=0,  # Start fresh
    global_step=0,
    model=model,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    noise_scheduler=noise_scheduler,
    config=config
)
```

---

## 10. Summary

### When to Use Each Format

**Use Training Checkpoint (.pth) when:**
- ✓ Resuming interrupted training
- ✓ Fine-tuning with optimizer state
- ✓ Reproducing exact training conditions
- ✓ Long training runs that might crash

**Use Pipeline Checkpoint (.safetensors) when:**
- ✓ Running inference/translation
- ✓ Sharing models with others
- ✓ Deploying to production
- ✓ Using with Hugging Face Diffusers library

### Quick Reference

```bash
# Train with checkpointing
python train.py ... --save_model_epochs 20 --output_dir ./checkpoints

# Resume training
python train.py ... --resume_from_checkpoint ./checkpoints/checkpoint_epoch_100.pth

# Inference
python translation_2d.py ... --selected_epoch 100 --output_dir ./checkpoints
```

**Checkpoint files saved:**
- `checkpoint_epoch_N.pth` → Use for resuming training
- `model_epoch_N/` → Use for inference

---

For questions or issues, please check the troubleshooting section or open an issue on GitHub.
