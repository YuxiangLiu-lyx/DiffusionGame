"""
DDPM (Denoising Diffusion Probabilistic Model) implementation.
Forward process: q(x_t | x_0), Reverse process: p(x_{t-1} | x_t)
"""
import torch
import torch.nn.functional as F
import numpy as np


class DDPMScheduler:
    """
    Linear noise schedule for DDPM.
    """
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device='cpu'):
        self.num_timesteps = num_timesteps
        self.device = device
        
        # Linear schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # Pre-compute values for noise/denoise
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
    
    def add_noise(self, x0, t, noise=None):
        """
        Forward process: q(x_t | x_0)
        Add noise to clean image at timestep t.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise
        return sqrt_alpha_t * x0 + sqrt_one_minus_alpha_t * noise, noise
    
    def denoise_step(self, model, x_t, t):
        """
        Reverse process: p(x_{t-1} | x_t)
        Single denoising step.
        """
        batch_size = x_t.shape[0]
        
        # Predict noise
        with torch.no_grad():
            predicted_noise = model(x_t, t)
        
        # Get parameters
        alpha_t = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod_t = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        beta_t = self.betas[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Predicted x_0
        pred_x0 = (x_t - sqrt_one_minus_alpha_cumprod_t * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
        
        # Mean of reverse process
        model_mean = (torch.sqrt(alpha_t) * (1.0 - self.alphas_cumprod_prev[t].view(-1, 1, 1, 1)) * x_t + 
                     torch.sqrt(self.alphas_cumprod_prev[t].view(-1, 1, 1, 1)) * beta_t * pred_x0) / (1.0 - alpha_cumprod_t)
        
        if t[0] == 0:
            return model_mean
        else:
            # Add noise
            variance = self.posterior_variance[t].view(-1, 1, 1, 1)
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(variance) * noise
    
    @torch.no_grad()
    def sample(self, model, batch_size, img_shape=(3, 32, 32)):
        """
        Full reverse process: generate images from noise.
        """
        model.eval()
        
        # Start from pure noise
        x = torch.randn(batch_size, *img_shape, device=self.device)
        
        # Gradually denoise
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            x = self.denoise_step(model, x, t_batch)
        
        return x


def compute_loss(model, x0, scheduler, device):
    """
    Training loss: MSE between predicted and actual noise.
    """
    batch_size = x0.shape[0]
    
    # Random timesteps
    t = torch.randint(0, scheduler.num_timesteps, (batch_size,), device=device)
    
    # Add noise
    noise = torch.randn_like(x0)
    x_noisy, _ = scheduler.add_noise(x0, t, noise)
    
    # Predict noise
    predicted_noise = model(x_noisy, t)
    
    # MSE loss
    loss = F.mse_loss(predicted_noise, noise)
    return loss


if __name__ == "__main__":
    # Quick test
    scheduler = DDPMScheduler(num_timesteps=1000, device='cpu')
    x0 = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 1000, (4,))
    x_noisy, noise = scheduler.add_noise(x0, t)
    print(f"Original: {x0.shape}, range [{x0.min():.2f}, {x0.max():.2f}]")
    print(f"Noisy: {x_noisy.shape}, range [{x_noisy.min():.2f}, {x_noisy.max():.2f}]")

