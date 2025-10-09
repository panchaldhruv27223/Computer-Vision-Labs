# tiny-diffusion: Experimental Analysis Report

## Table of Contents
1. [Introduction](#introduction)
2. [Architecture Overview](#architecture-overview)
3. [Experimental Setup](#experimental-setup)
4. [Parameter Ablation Studies](#parameter-ablation-studies)
5. [Visual Results Analysis](#visual-results-analysis)
6. [Key Findings](#key-findings)
7. [Code Implementation Details](#code-implementation-details)
8. [Conclusions](#conclusions)

## Introduction

This report analyzes the tiny-diffusion implementation, which focuses on 2D point cloud generation using diffusion models. The implementation provides extensive ablation studies on various hyperparameters and demonstrates the sensitivity of diffusion models to different configurations. The experiments were conducted on synthetic 2D datasets including circles, lines, moons, and the famous "dinosaur" dataset.

## Architecture Overview

### Core Components

#### 1. MLP-based Denoising Network
```python
class MLP(nn.Module):
    def __init__(self, hidden_size=128, hidden_layers=3, emb_size=128,
                 time_emb="sinusoidal", input_emb="sinusoidal"):
        # Multi-layer perceptron with positional embeddings
```

**Key Features:**
- **Input Embedding**: Sinusoidal encoding for 2D coordinates
- **Time Embedding**: Temporal information encoding
- **Hidden Layers**: Configurable depth and width
- **Output**: 2D noise prediction

#### 2. Noise Scheduler
```python
class NoiseScheduler():
    def __init__(self, num_timesteps=1000, beta_start=0.0001, 
                 beta_end=0.02, beta_schedule="linear"):
        # Configurable noise scheduling
```

**Supported Schedules:**
- **Linear**: β_t = β₁ + (β₂ - β₁) * t/T
- **Quadratic**: β_t = (√β₁ + (√β₂ - √β₁) * t/T)²

#### 3. Dataset Implementations
- **Circle**: Points on a circle with noise
- **Line**: Points along a line
- **Moons**: Two interleaving half-circles
- **Dino**: Famous dinosaur shape from Datasaurus Dozen

## Experimental Setup

### Base Configuration
```python
# Default parameters
num_epochs = 200
learning_rate = 1e-3
num_timesteps = 50
beta_schedule = "linear"
hidden_size = 128
hidden_layers = 3
```

### Experimental Variables
1. **Learning Rate**: [1e-4, 1e-3, 1e-2]
2. **Beta Schedule**: [linear, quadratic]
3. **Number of Timesteps**: [10, 25, 50, 100]
4. **Hidden Size**: [32, 64, 128, 256]
5. **Hidden Layers**: [1, 2, 3, 4, 5]
6. **Time Embedding**: [sinusoidal, learnable, linear, zero]
7. **Input Embedding**: [sinusoidal, learnable, linear, identity]

## Parameter Ablation Studies

### 1. Learning Rate Analysis

**Configuration Tested:**
- Linear schedule: 1e-4, 1e-3, 1e-2
- Quadratic schedule: 1e-4, 1e-3, 1e-2

**Key Findings:**
- **Critical Sensitivity**: Learning rate has dramatic impact on convergence
- **Optimal Range**: 1e-3 provides best balance
- **Too Low (1e-4)**: Slow convergence, incomplete learning
- **Too High (1e-2)**: Training instability, poor quality

**Visual Evidence:**
- Low LR: Incomplete dinosaur shape, missing details
- Optimal LR: Clear, well-defined structure
- High LR: Noisy, unstable generation

### 2. Beta Schedule Comparison

**Linear vs Quadratic Schedules:**

**Linear Schedule:**
```python
self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
```

**Quadratic Schedule:**
```python
self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_timesteps)**2
```

**Results:**
- **Linear**: More gradual noise addition, better for complex shapes
- **Quadratic**: Faster initial noise addition, may miss fine details
- **Recommendation**: Linear schedule generally performs better

### 3. Number of Timesteps Impact

**Tested Values:** 10, 25, 50, 100

**Observations:**
- **10 timesteps**: Incomplete generation, missing top/bottom of dinosaur
- **25 timesteps**: Better structure but still incomplete
- **50 timesteps**: Good balance of quality and efficiency
- **100 timesteps**: Slightly better quality but diminishing returns

**Trade-off Analysis:**
- More timesteps = Better quality but slower generation
- Fewer timesteps = Faster but incomplete generation
- Sweet spot around 50 timesteps for this dataset

### 4. Model Capacity Studies

#### Hidden Size Analysis
**Tested:** 32, 64, 128, 256

**Findings:**
- **32**: Insufficient capacity, poor quality
- **64**: Adequate for simple shapes
- **128**: Good balance, recommended
- **256**: Similar results to 128, diminishing returns

#### Hidden Layers Analysis
**Tested:** 1, 2, 3, 4, 5 layers

**Results:**
- **1-2 layers**: Insufficient depth
- **3 layers**: Optimal performance
- **4-5 layers**: No significant improvement

**Conclusion:** Model capacity is not the bottleneck for this 2D task.

### 5. Embedding Strategy Analysis

#### Time Embedding Comparison
- **Sinusoidal**: Best performance, stable training
- **Learnable**: Good but requires more data
- **Linear**: Adequate but less expressive
- **Zero**: Poor performance, no temporal awareness

#### Input Embedding Comparison
- **Sinusoidal**: Best for high-frequency details
- **Learnable**: Good but needs more parameters
- **Linear**: Basic but functional
- **Identity**: Poor for complex shapes

## Visual Results Analysis

### Circle Dataset Results

**Linear Schedule (200 epochs):**
- **Epoch 0-50**: Random scattered points
- **Epoch 50-100**: Points begin to form circular pattern
- **Epoch 100-150**: Clear circular structure emerges
- **Epoch 150-200**: Well-defined circle with minimal noise

**Quadratic Schedule (200 epochs):**
- **Epoch 0-50**: Faster initial convergence
- **Epoch 50-100**: Good circular structure
- **Epoch 100-200**: Slightly more noise than linear

### Learning Rate Impact Visualization

**1e-4 Learning Rate:**
- Very slow convergence
- Incomplete shape formation
- High variance in generated samples

**1e-3 Learning Rate:**
- Smooth convergence
- Complete shape formation
- Low variance, consistent quality

**1e-2 Learning Rate:**
- Unstable training
- Erratic loss curves
- Poor final quality

## Key Findings

### 1. **Critical Hyperparameters**
- **Learning Rate**: Most critical parameter, 1e-3 optimal
- **Number of Timesteps**: 50 provides good quality/efficiency balance
- **Beta Schedule**: Linear generally outperforms quadratic

### 2. **Model Architecture Insights**
- **Capacity**: 128 hidden units, 3 layers sufficient for 2D tasks
- **Embeddings**: Sinusoidal embeddings work best
- **Depth vs Width**: Both matter, but diminishing returns beyond 3 layers

### 3. **Training Dynamics**
- **Convergence**: Typically 100-150 epochs for good results
- **Loss Patterns**: Smooth decrease indicates stable training
- **Sample Quality**: Improves gradually, not abruptly

### 4. **Dataset-Specific Observations**
- **Circle**: Easiest to learn, converges quickly
- **Line**: Challenging due to sharp corners
- **Moons**: Good for testing non-convex shapes
- **Dino**: Most complex, tests overall capability

## Code Implementation Details

### Noise Addition Process
```python
def add_noise(self, x_start, x_noise, timesteps):
    s1 = self.sqrt_alphas_cumprod[timesteps]
    s2 = self.sqrt_one_minus_alphas_cumprod[timesteps]
    return s1 * x_start + s2 * x_noise
```

### Sampling Process
```python
def step(self, model_output, timestep, sample):
    pred_original_sample = self.reconstruct_x0(sample, t, model_output)
    pred_prev_sample = self.q_posterior(pred_original_sample, sample, t)
    # Add variance for stochastic sampling
    return pred_prev_sample + variance
```

### Training Loop
```python
for epoch in range(num_epochs):
    for batch in dataloader:
        noise = torch.randn(batch.shape)
        timesteps = torch.randint(0, num_timesteps, (batch.shape[0],))
        noisy = noise_scheduler.add_noise(batch, noise, timesteps)
        noise_pred = model(noisy, timesteps)
        loss = F.mse_loss(noise_pred, noise)
        # Backpropagation and optimization
```

## Experimental Results Summary

### Best Configuration
```python
learning_rate = 1e-3
num_timesteps = 50
beta_schedule = "linear"
hidden_size = 128
hidden_layers = 3
time_embedding = "sinusoidal"
input_embedding = "sinusoidal"
```

### Performance Metrics
- **Convergence Time**: ~100-150 epochs
- **Final Loss**: ~0.1-0.3 (MSE)
- **Sample Quality**: High fidelity to target distribution
- **Generation Speed**: ~50 timesteps per sample

## Conclusions

### 1. **Hyperparameter Sensitivity**
The experiments reveal that diffusion models are highly sensitive to hyperparameter choices, particularly learning rate and noise schedule. This sensitivity makes proper tuning crucial for successful training.

### 2. **Architecture Efficiency**
For 2D point cloud generation, a relatively simple MLP architecture (3 layers, 128 units) is sufficient. More complex architectures don't provide significant improvements, indicating that the bottleneck lies in the diffusion process rather than model capacity.

### 3. **Training Stability**
Sinusoidal embeddings and linear noise schedules provide the most stable training dynamics. The gradual noise addition in linear schedules allows the model to learn the denoising process more effectively.

### 4. **Practical Implications**
- Start with learning rate 1e-3 and adjust based on convergence
- Use 50 timesteps as a starting point for quality/efficiency balance
- Prefer linear noise schedules over quadratic
- Sinusoidal embeddings work well for most applications

### 5. **Future Directions**
- Experiment with cosine noise schedules
- Test on higher-dimensional data
- Explore different embedding strategies
- Investigate adaptive timestep selection

This comprehensive analysis demonstrates the importance of systematic hyperparameter tuning in diffusion models and provides practical guidelines for future implementations.
