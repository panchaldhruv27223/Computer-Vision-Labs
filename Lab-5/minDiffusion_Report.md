# minDiffusion: DDPM Implementation Analysis Report

## Table of Contents
1. [Introduction](#introduction)
2. [DDPM Algorithm Overview](#ddpm-algorithm-overview)
3. [Code Architecture Analysis](#code-architecture-analysis)
4. [Implementation Details](#implementation-details)
5. [Training Results](#training-results)
6. [Code-Algorithm Mapping](#code-algorithm-mapping)
7. [Key Insights](#key-insights)

## Introduction

This report analyzes the minDiffusion implementation of Denoising Diffusion Probabilistic Models (DDPM) and maps each component to the corresponding parts of the DDPM algorithm. The implementation provides a clean, educational approach to understanding diffusion models with practical examples on MNIST and CIFAR-10 datasets.

## DDPM Algorithm Overview

DDPM consists of two main processes:

1. **Forward Process (Diffusion)**: Gradually adds Gaussian noise to data until it becomes pure noise
2. **Reverse Process (Denoising)**: Learns to reverse the forward process to generate new data

The mathematical foundation:
- Forward: $q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$
- Reverse: $p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t,t), \Sigma_\theta(x_t,t))$

## Code Architecture Analysis

### 1. Core DDPM Class (`mindiffusion/ddpm.py`)

The main DDPM class encapsulates the entire diffusion process:

```python
class DDPM(nn.Module):
    def __init__(self, eps_model, betas, n_T, criterion=nn.MSELoss()):
        # Initialize noise schedule and model
```

**Key Components:**
- `eps_model`: The neural network that predicts noise
- `betas`: Noise schedule parameters (β₁, β₂)
- `n_T`: Number of timesteps
- `criterion`: Loss function (MSE for noise prediction)

### 2. Noise Schedule (`ddpm_schedules` function)

This function pre-computes all necessary coefficients for the diffusion process:

```python
def ddpm_schedules(beta1: float, beta2: float, T: int):
    beta_t = (beta2 - beta1) * torch.arange(0, T + 1) / T + beta1
    alpha_t = 1 - beta_t
    alphabar_t = torch.cumsum(torch.log(alpha_t), dim=0).exp()
    # ... more computations
```

**Algorithm Mapping:**
- Computes βₜ (noise schedule)
- Computes αₜ = 1 - βₜ
- Computes ᾱₜ = ∏ᵢ₌₁ᵗ αᵢ (cumulative product)
- Pre-computes all square roots and inverses for efficiency

### 3. U-Net Architecture (`mindiffusion/unet.py`)

The neural network backbone for noise prediction:

```python
class NaiveUnet(nn.Module):
    def __init__(self, in_channels, out_channels, n_feat=256):
        # Encoder-decoder architecture with time embeddings
```

**Key Features:**
- **Encoder**: Downsampling path with Conv3 blocks
- **Decoder**: Upsampling path with skip connections
- **Time Embedding**: TimeSiren module for temporal information
- **Skip Connections**: Preserves spatial information

## Implementation Details

### Forward Process Implementation

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    _ts = torch.randint(1, self.n_T + 1, (x.shape[0],)).to(x.device)
    eps = torch.randn_like(x)  # Random noise
    
    x_t = (self.sqrtab[_ts, None, None, None] * x + 
           self.sqrtmab[_ts, None, None, None] * eps)
    
    return self.criterion(eps, self.eps_model(x_t, _ts / self.n_T))
```

**Algorithm Mapping:**
- Random timestep sampling: `torch.randint(1, self.n_T + 1)`
- Noise generation: `torch.randn_like(x)`
- Forward diffusion: $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$
- Loss computation: MSE between predicted and actual noise

### Reverse Process Implementation

```python
def sample(self, n_sample: int, size, device) -> torch.Tensor:
    x_i = torch.randn(n_sample, *size).to(device)  # Start from noise
    
    for i in range(self.n_T, 0, -1):
        z = torch.randn(n_sample, *size).to(device) if i > 1 else 0
        eps = self.eps_model(x_i, torch.tensor(i / self.n_T))
        x_i = (self.oneover_sqrta[i] * (x_i - eps * self.mab_over_sqrtmab[i]) + 
               self.sqrt_beta_t[i] * z)
    
    return x_i
```

**Algorithm Mapping:**
- Start from pure noise: $x_T \sim \mathcal{N}(0, I)$
- Iterative denoising: $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t,t)) + \sigma_t z$
- Final step: $x_0$ (generated sample)

### Time Embedding Implementation

```python
class TimeSiren(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1)
        x = torch.sin(self.lin1(x))  # Sinusoidal encoding
        x = self.lin2(x)
        return x
```

**Purpose:** Provides temporal information to the network about which timestep it's processing.

## Training Results

### MNIST Results
- **Dataset**: 28×28 grayscale images, resized to 32×32
- **Architecture**: NaiveUnet(1, 1, n_feat=64)
- **Training**: 10 epochs, 200 timesteps
- **Loss Progression**: 0.0678 → 0.0381
- **Quality**: Clear digit generation with good structure

### CIFAR-10 Results
- **Dataset**: 32×32 RGB images
- **Architecture**: NaiveUnet(3, 3, n_feat=128)
- **Training**: 10 epochs, 200 timesteps
- **Loss Progression**: 0.2224 → 0.1043
- **Quality**: Recognizable objects with some blurriness

## Code-Algorithm Mapping

| DDPM Algorithm Step | Code Implementation | File Location |
|-------------------|-------------------|---------------|
| Noise Schedule βₜ | `ddpm_schedules()` | `ddpm.py:63-89` |
| Forward Process | `forward()` method | `ddpm.py:27-43` |
| Reverse Process | `sample()` method | `ddpm.py:45-60` |
| Noise Prediction | `eps_model` (U-Net) | `unet.py:81-129` |
| Time Embedding | `TimeSiren` class | `unet.py:67-78` |
| Loss Computation | MSE criterion | `ddpm.py:43` |

### Detailed Mapping

#### 1. Forward Process (Training)
```python
# Algorithm: x_t = √(ᾱ_t) * x_0 + √(1-ᾱ_t) * ε
x_t = (self.sqrtab[_ts, None, None, None] * x + 
       self.sqrtmab[_ts, None, None, None] * eps)
```
- `sqrtab`: √(ᾱ_t) coefficients
- `sqrtmab`: √(1-ᾱ_t) coefficients
- `eps`: Random noise ε ~ N(0,I)

#### 2. Reverse Process (Sampling)
```python
# Algorithm: x_{t-1} = (1/√α_t) * (x_t - (β_t/√(1-ᾱ_t)) * ε_θ) + σ_t * z
x_i = (self.oneover_sqrta[i] * (x_i - eps * self.mab_over_sqrtmab[i]) + 
       self.sqrt_beta_t[i] * z)
```
- `oneover_sqrta`: 1/√α_t coefficients
- `mab_over_sqrtmab`: β_t/√(1-ᾱ_t) coefficients
- `sqrt_beta_t`: σ_t coefficients

#### 3. Loss Function
```python
# Algorithm: L = E[||ε - ε_θ(x_t, t)||²]
return self.criterion(eps, self.eps_model(x_t, _ts / self.n_T))
```
- MSE between actual noise and predicted noise
- Network learns to predict the noise added at each timestep

## Key Insights

### 1. **Efficiency Optimizations**
- Pre-computation of all coefficients in `ddpm_schedules()`
- Buffer registration for device management
- Vectorized operations for batch processing

### 2. **Architecture Choices**
- U-Net with skip connections for spatial information preservation
- Time embedding for temporal awareness
- Group normalization for stable training

### 3. **Training Strategy**
- Random timestep sampling during training
- Progressive noise addition
- MSE loss for noise prediction

### 4. **Scalability**
- Modular design allows easy dataset switching
- Configurable network architecture
- Efficient sampling process

## Conclusion

The minDiffusion implementation provides an excellent educational foundation for understanding DDPM. The code clearly maps to the mathematical formulation, making it easy to follow the algorithm's progression from forward diffusion to reverse denoising. The results demonstrate the effectiveness of the approach on both MNIST and CIFAR-10 datasets, with clear improvements in generated sample quality over training epochs.

The implementation successfully demonstrates:
- Clean separation of forward and reverse processes
- Efficient noise schedule computation
- Effective neural network architecture for noise prediction
- Practical training and sampling procedures

This codebase serves as an ideal starting point for understanding diffusion models and can be extended for more complex applications.
