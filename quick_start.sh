#!/bin/bash
# Quick start script for the diffusion model experiment

echo "Diffusion Model Training"

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Training with 3000 images, 64x64 resolution..."

python src/train.py \
  --num-samples 3000 \
  --epochs 120 \
  --batch-size 16 \
  --save-every 20

echo ""
echo "Generating images..."

python src/generate.py \
  --checkpoint checkpoints/model_epoch120.pt \
  --num-images 16 \
  --filename generated_64x64.png

echo ""
echo "Complete! Check samples/ folder."

