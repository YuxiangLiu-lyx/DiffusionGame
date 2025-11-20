"""
Training script for diffusion model.
"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import argparse
from pathlib import Path

from model import SimpleUNet, count_parameters
from diffusion import DDPMScheduler, compute_loss
import glob


def get_limited_dataset(num_samples=1000, batch_size=32):
    """Load CIFAR10 with limited samples, resized to 64x64"""
    transform = transforms.Compose([
        transforms.Resize(64),  # Resize to 64x64
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Scale to [-1, 1]
    ])
    
    full_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    
    # Take only a subset
    indices = torch.randperm(len(full_dataset))[:num_samples]
    limited_dataset = Subset(full_dataset, indices)
    
    loader = DataLoader(limited_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    print(f"Dataset size: {len(limited_dataset)} images")
    return loader


def find_matching_checkpoint(args):
    """Find checkpoint with matching training parameters"""
    if args.force_restart:
        return None
    
    checkpoint_dir = Path('checkpoints')
    if not checkpoint_dir.exists():
        return None
    
    checkpoints = sorted(glob.glob(str(checkpoint_dir / 'model_epoch*.pt')))
    if not checkpoints:
        return None
    
    # Check each checkpoint from newest to oldest
    for ckpt_path in reversed(checkpoints):
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            ckpt_args = ckpt.get('args', {})
            
            # Match critical parameters
            if (ckpt_args.get('num_samples') == args.num_samples and
                ckpt_args.get('batch_size') == args.batch_size and
                ckpt_args.get('channels') == args.channels and
                ckpt_args.get('timesteps') == args.timesteps):
                return ckpt_path
        except:
            continue
    
    return None


def train(args):
    """Main training loop"""
    # Device selection: CUDA > MPS > CPU
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    
    # Model and scheduler
    model = SimpleUNet(base_channels=args.channels).to(device)
    scheduler = DDPMScheduler(num_timesteps=args.timesteps, device=device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Auto-detect matching checkpoint
    start_epoch = 0
    matching_ckpt = find_matching_checkpoint(args)
    
    if matching_ckpt:
        print(f"\nFound matching checkpoint: {matching_ckpt}")
        checkpoint = torch.load(matching_ckpt, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        print(f"Resuming from epoch {start_epoch}, previous loss: {checkpoint['loss']:.4f}")
        print(f"Will continue training to epoch {args.epochs}\n")
    else:
        print("\nNo matching checkpoint found. Starting from scratch.\n")
    
    # Data
    train_loader = get_limited_dataset(args.num_samples, args.batch_size)
    
    # Training
    model.train()
    for epoch in range(start_epoch, args.epochs):
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch_idx, (images, _) in enumerate(pbar):
            images = images.to(device)
            
            # Compute loss
            loss = compute_loss(model, images, scheduler, device)
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Avg Loss = {avg_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            checkpoint_path = Path('checkpoints') / f'model_epoch{epoch+1}.pt'
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'args': vars(args)
            }, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    
    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Diffusion Model')
    parser.add_argument('--num-samples', type=int, default=1000,
                       help='Number of training images (default: 1000)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=2e-4,
                       help='Learning rate (default: 2e-4)')
    parser.add_argument('--timesteps', type=int, default=1000,
                       help='Number of diffusion timesteps (default: 1000)')
    parser.add_argument('--channels', type=int, default=64,
                       help='Base channels for U-Net (default: 64)')
    parser.add_argument('--save-every', type=int, default=10,
                       help='Save checkpoint every N epochs (default: 10)')
    parser.add_argument('--force-restart', action='store_true',
                       help='Force training from scratch, ignore existing checkpoints')
    
    args = parser.parse_args()
    
    print("Diffusion Model Training")
    print(f"Samples: {args.num_samples}, Epochs: {args.epochs}, Batch: {args.batch_size}")
    
    # Check if forcing restart
    if args.force_restart:
        print("Force restart enabled. Ignoring existing checkpoints.")
    
    train(args)

