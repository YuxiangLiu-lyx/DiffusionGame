"""
Generate images using trained diffusion model.
"""
import torch
import torchvision
from torchvision.utils import save_image, make_grid
import argparse
from pathlib import Path
import matplotlib.pyplot as plt

from model import SimpleUNet
from diffusion import DDPMScheduler


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model args
    model_args = checkpoint.get('args', {})
    channels = model_args.get('channels', 64)
    timesteps = model_args.get('timesteps', 1000)
    
    # Load model
    model = SimpleUNet(base_channels=channels).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create scheduler
    scheduler = DDPMScheduler(num_timesteps=timesteps, device=device)
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Training loss: {checkpoint['loss']:.4f}")
    
    return model, scheduler


@torch.no_grad()
def generate_images(model, scheduler, num_images=16, device='cuda'):
    """Generate images from noise"""
    print(f"Generating {num_images} images...")
    
    images = scheduler.sample(model, num_images, img_shape=(3, 64, 64))
    
    # Scale from [-1, 1] to [0, 1]
    images = (images + 1) / 2
    images = torch.clamp(images, 0, 1)
    
    return images


def visualize_and_save(images, output_dir='samples', filename='generated.png'):
    """Save generated images as grid"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Create grid
    grid = make_grid(images, nrow=4, padding=2, normalize=False)
    
    # Save
    save_path = output_path / filename
    save_image(grid, save_path)
    print(f"Saved to: {save_path}")
    
    # Also display with matplotlib
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.title('Generated Images from Diffusion Model')
    plt.tight_layout()
    plt.savefig(output_path / f'grid_{filename}', dpi=150, bbox_inches='tight')
    print(f"Grid saved to: {output_path / f'grid_{filename}'}")


def main(args):
    # Device selection: CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    
    # Load model
    model, scheduler = load_model(args.checkpoint, device)
    
    # Generate
    print("\nGenerating images...")
    images = generate_images(model, scheduler, args.num_images, device)
    
    # Save
    visualize_and_save(images, args.output_dir, args.filename)
    
    print("\nGeneration complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate Images with Diffusion Model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num-images', type=int, default=16,
                       help='Number of images to generate (default: 16)')
    parser.add_argument('--output-dir', type=str, default='samples',
                       help='Output directory (default: samples)')
    parser.add_argument('--filename', type=str, default='generated.png',
                       help='Output filename (default: generated.png)')
    
    args = parser.parse_args()
    
    print("Diffusion Model Image Generation")
    
    main(args)

