# Progressive UNet Denoising Autoencoder

Image denoising system using a noise-conditioned Progressive UNet autoencoder. The network removes Gaussian noise at variable levels (0.1-1.0) from pet images, trained on the Oxford IIIT Pet dataset.

## Project Overview

A single model handles multiple noise intensities by conditioning on the noise level via FiLM (Feature-wise Linear Modulation). The network learns to predict the noise residual rather than the clean image directly, enabling faster convergence and better results.

### Key Features

- **Multi-noise-level denoising**: Handles 4 noise levels (0.1, 0.4, 0.7, 1.0) with one model
- **Noise-level conditioning**: FiLM modulation at every conv block, driven by sinusoidal noise embedding
- **Curriculum learning**: Progressive training from easy to hard noise levels
- **Interactive UI**: Upload images, adjust noise, view denoised results
- **Global residual learning**: Predicts noise residual for easier optimization

## Architecture

```
INPUT (B,3,128,128) + NOISE LEVEL sigma
  |
  [Sinusoidal Embed -> MLP] -> noise_emb (B,128)
  |
  [Stem Conv 3->32] -> (B,32,128,128)
  |
  [Encoder Block 1: 32->32]   skip0   -> downsample -> (B,32,64,64)
  [Encoder Block 2: 32->64]   skip1   -> downsample -> (B,64,32,32)
  [Encoder Block 3: 64->128]  skip2   -> downsample -> (B,128,16,16)
  |
  [Bottleneck: 128->256, Self-Attention (4 heads), 256->256]
  |
  [Decoder Block 3: 256+128->128]  <- skip2   upsample -> (B,128,32,32)
  [Decoder Block 2: 128+64->64]   <- skip1   upsample -> (B,64,64,64)
  [Decoder Block 1: 64+32->32]    <- skip0   upsample -> (B,32,128,128)
  |
  [Head Conv 32->3] -> residual
  |
  OUTPUT = clamp(INPUT + residual, 0, 1)
```

| Property | Value |
|----------|-------|
| Parameters | ~3.15M |
| Input/Output | (B, 3, 128, 128) RGB |
| Noise conditioning | Sinusoidal(64) + MLP -> FiLM |
| Normalization | GroupNorm (8 groups) |
| Activation | SiLU (Swish) |
| Attention | Self-attention at 16x16 bottleneck |
| Loss | L1 + 0.2 * (1 - SSIM) |

## Dataset

Oxford IIIT Pet dataset (cats and dogs).

| Property | Value |
|----------|-------|
| Source | `C:\AIDevelopmentCourse\L-40\L-39-CatsAndDogsNeuralNet\data\oxford-iiit-pet` |
| Total images | 7,390 (2,371 cats + 4,978 dogs, unbalanced) |
| Train/Val split | 80% / 20% (~5,912 train / ~1,478 val) |
| Image size | 128x128 RGB, normalized to [0, 1] |
| Noise levels | [0.1, 0.4, 0.7, 1.0] |

## Training

### Hardware Requirements

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA RTX 5080 (16 GB VRAM) |
| VRAM usage | ~1.0 GB |
| Training time | ~35 min (200 epochs) |

### Curriculum Learning Schedule

| Phase | Epochs | Noise Levels |
|-------|--------|-------------|
| 1 | 1-15 | {0.1} |
| 2 | 16-35 | {0.1, 0.4} |
| 3 | 36-55 | {0.1, 0.4, 0.7} |
| 4 | 56-180 | {0.1, 0.4, 0.7, 1.0} |
| 5 | 181-200 | All (fine-tune, LR=1e-5) |

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-2 |
| Batch size | 32 |
| Epochs | 200 |
| LR schedule | CosineAnnealingLR |
| Gradient clipping | max_norm=1.0 |

## Project Structure

```
L-43-ProgressiveUnetArchitectures/
├── README.md                  # This file
├── PRD.md                     # Product requirements document
├── ARCHITECTURE.md            # Detailed architecture design
├── tasks.json                 # Implementation task tracking
├── requirements.txt           # Python dependencies
├── config.yaml                # Training configuration
├── main.py                    # Entry point (--train, --evaluate, --ui)
├── model.py                   # Network architecture (PyTorch)
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration loader
│   ├── data_loader.py         # Dataset and DataLoader
│   ├── noise.py               # Noise addition module
│   ├── train.py               # Training loop
│   ├── evaluate.py            # Evaluation and visualization
│   └── ui.py                  # Gradio user interface
├── data/
│   └── oxford-iiit-pet/       # Dataset (copied from source)
├── models/
│   └── best_model.pth         # Trained model checkpoint
├── training_results/
│   ├── loss_curve.png         # Training/validation loss plot
│   ├── error_metrics.png      # Error metrics visualization
│   ├── confusion_matrix.png   # Performance matrix across noise levels
│   └── training_history.json  # Training metrics log
└── custom_predictions_result/
    └── (saved UI comparison screenshots)
```

## Usage

### Training
```bash
python main.py --train
```

### Evaluation
```bash
python main.py --evaluate
```

### Launch UI
```bash
python main.py --ui
```

The UI provides:
- Image upload (JPEG, PNG, BMP)
- Noise level slider (0.0 - 1.0)
- Side-by-side display: Original | Noisy | Denoised
- Save comparison to `custom_predictions_result/`

## Training Results

Generated in `training_results/`:
- **loss_curve.png**: Train and validation loss over epochs
- **error_metrics.png**: PSNR/SSIM metrics per noise level
- **confusion_matrix.png**: Performance matrix (noise level vs quality)
- **Sample outputs**: Denoised comparisons at each noise level

### Expected Performance

| Noise Level (sigma) | Target PSNR | Target SSIM |
|---------------------|-------------|-------------|
| 0.1 | 33-38 dB | 0.94-0.98 |
| 0.4 | 27-32 dB | 0.85-0.93 |
| 0.7 | 24-28 dB | 0.75-0.85 |
| 1.0 | 21-25 dB | 0.60-0.78 |

## Tech Stack

- Python 3.8+
- PyTorch (CUDA)
- Gradio (UI)
- Matplotlib / Seaborn (visualization)
- NumPy / Pillow (image processing)
