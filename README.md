# DiffusionGame

Diffusion model implementation with CIFAR10 dataset.

## Overview

- Training data: CIFAR10 (configurable subset, resized to 64×64)
- Architecture: U-Net with time embedding
- Algorithm: DDPM (Denoising Diffusion Probabilistic Model)
- Image size: 64×64 RGB

## Project Structure

```
DiffusionGame/
├── src/
│   ├── model.py          # U-Net model
│   ├── diffusion.py      # Noise scheduler and diffusion process
│   ├── train.py          # Training loop
│   └── generate.py       # Image generation
├── data/                 # CIFAR10 data (auto-downloaded)
├── checkpoints/          # Model checkpoints
├── samples/              # Generated images
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Train the Model

```bash
# Train with 1000 images
python src/train.py --num-samples 1000 --epochs 50

# Train with 5000 images
python src/train.py --num-samples 5000 --epochs 100
```

### Generate Images

```bash
# Generate 16 images
python src/generate.py --checkpoint checkpoints/model_epoch50.pt --num-images 16
```

## Arguments

- `--num-samples`: Number of training images from CIFAR10
- `--epochs`: Training epochs
- `--batch-size`: Batch size
- `--timesteps`: Number of diffusion timesteps (default: 1000)
- `--channels`: U-Net base channels (default: 64)
- `--lr`: Learning rate (default: 2e-4)
- `--force-restart`: Force training from scratch

