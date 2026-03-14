"""Noise level embedding modules for noise-conditioned denoising.

This module contains components for converting scalar noise levels (sigma values)
into high-dimensional embeddings that can be used to condition the denoising network.

WHY THIS MODULE EXISTS:
- Neural networks cannot directly use scalar values effectively for conditioning
- High-dimensional embeddings provide rich, learnable representations
- Sinusoidal embeddings (from Transformer architecture) are proven effective for
  positional/scalar encoding

ARCHITECTURE CHOICES:
- SinusoidalEmbedding: Maps sigma to frequency-based encoding (no learnable params)
- NoiseEmbedding: Adds a 2-layer MLP on top for learned, task-specific features

This follows the approach from:
- Vaswani et al. (2017) - "Attention Is All You Need" (positional encoding)
- Ho et al. (2020) - "Denoising Diffusion Probabilistic Models" (time/noise embedding)
"""

import math

import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal positional embedding for noise level conditioning.

    Maps a scalar sigma to a high-dimensional vector using sinusoidal
    functions at multiple frequencies. This is a deterministic, non-learned
    transformation that provides smooth, periodic features.

    WHY SINUSOIDAL:
    - Continuous and smooth: small changes in sigma -> small changes in embedding
    - Periodic at different frequencies: captures both coarse and fine-grained info
    - No learned parameters: generalizes to unseen sigma values
    - Proven effective in Transformers (positional encoding) and diffusion models

    IMPLEMENTATION DETAILS:
    - Uses frequencies that decay exponentially (log-spaced)
    - Multiplies sigma by 1000 to spread values across meaningful frequency range
    - Outputs [sin(f1*sigma), sin(f2*sigma), ..., cos(f1*sigma), cos(f2*sigma), ...]
    - Half the dimensions use sine, half use cosine (complementary phase)

    Args:
        dim: Output embedding dimension (must be even for sin/cos pairing).
             Typical values: 32, 64, 128
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        assert dim % 2 == 0, "Embedding dimension must be even for sin/cos pairing."
        self.dim = dim

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        """Compute sinusoidal embedding for noise levels.

        The embedding uses exponentially-spaced frequencies to capture both
        low-frequency (coarse) and high-frequency (fine) variations in sigma.

        Formula:
            frequencies[i] = exp(-log(10000) * i / (dim/2))
            embedding = [sin(sigma * f), ..., cos(sigma * f), ...]

        Args:
            sigma: Noise level tensor of shape (B,) or (B, 1) in [0, 1].
                   Example: [0.1, 0.4, 0.7, 1.0] for a batch of 4 images.

        Returns:
            Embedding of shape (B, dim).
            Example: sigma=[0.5] with dim=64 -> shape (1, 64)
        """
        # Normalize input shape to (B,)
        if sigma.dim() == 2:
            sigma = sigma.squeeze(-1)  # (B, 1) -> (B,)

        # Create exponentially-decaying frequencies
        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=sigma.device, dtype=torch.float32)
            / half_dim
        )  # (half_dim,) - ranges from 1.0 to ~0.0001

        # Compute angles: outer product of sigma and frequencies
        # Multiply by 1000 to spread sigma values (0-1) across meaningful range
        # Without this, low sigma values would be too close to zero
        angles = sigma.unsqueeze(-1) * frequencies.unsqueeze(0) * 1000.0
        # Shape: (B, half_dim)

        # Apply sin and cos to get complementary features
        # Concatenate: [sin features, cos features]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, dim)


class NoiseEmbedding(nn.Module):
    """Full noise level embedding: sinusoidal encoding + learned MLP.

    Combines a fixed sinusoidal embedding with a learnable 2-layer MLP to
    produce task-specific noise level representations.

    WHY TWO STAGES:
    1. Sinusoidal: Provides universal, smooth positional features (no learning)
    2. MLP: Learns task-specific transformations for denoising (learnable)

    ARCHITECTURE CHOICE - 2-layer MLP:
    - Layer 1: Projects sinusoidal features to higher dimension
    - SiLU activation: Smooth, non-monotonic (better than ReLU for continuous signals)
    - Layer 2: Projects to final embedding dimension
    - No final activation: allows full range of values for FiLM conditioning

    WHY SiLU (Swish):
    - Smooth gradient everywhere (unlike ReLU which has zero gradient for x < 0)
    - Self-gated: x * sigmoid(x) - balances identity and nonlinearity
    - Empirically performs better than ReLU in modern architectures

    Args:
        sinusoidal_dim: Dimension of sinusoidal encoding (default 64).
                        Smaller = less frequency resolution, larger = more detail
        embed_dim: Final embedding dimension (default 128).
                   This is injected into ConvBlocks via FiLM conditioning
    """

    def __init__(self, sinusoidal_dim: int = 64, embed_dim: int = 128):
        super().__init__()

        # Stage 1: Fixed sinusoidal encoding
        self.sinusoidal = SinusoidalEmbedding(sinusoidal_dim)

        # Stage 2: Learned projection
        # WHY Sequential: Simple feedforward path without branches
        self.mlp = nn.Sequential(
            nn.Linear(sinusoidal_dim, embed_dim),  # Project to target dimension
            nn.SiLU(),  # Smooth nonlinearity (better than ReLU for continuous data)
            nn.Linear(embed_dim, embed_dim),  # Second layer for more expressiveness
            # No final activation - allows full range for FiLM scale/shift parameters
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        """Embed noise level into a learned feature vector.

        Pipeline:
        1. sigma (scalar) -> SinusoidalEmbedding -> (B, sinusoidal_dim)
        2. (B, sinusoidal_dim) -> MLP -> (B, embed_dim)

        This embedding is then used for FiLM conditioning in ConvBlocks,
        allowing the network to adapt its processing based on noise level.

        Args:
            sigma: Noise level tensor (B,) or (B, 1) in [0, 1].
                   Example: 0.1 = light noise, 0.7 = heavy noise

        Returns:
            Noise embedding of shape (B, embed_dim).
            Used for FiLM (Feature-wise Linear Modulation) in the UNet.
        """
        # Apply sinusoidal encoding (no parameters)
        sin_emb = self.sinusoidal(sigma)  # (B, sinusoidal_dim)

        # Apply learned MLP transformation
        return self.mlp(sin_emb)  # (B, embed_dim)
