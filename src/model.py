"""Progressive UNet model for noise-level-conditioned image denoising.

This module assembles all components (embeddings, encoder, bottleneck, decoder)
into the complete ProgressiveUNet architecture.

WHY THIS IS THE TOP-LEVEL MODEL MODULE:
- Orchestrates all submodules into a coherent architecture
- Defines the forward pass and information flow
- Handles skip connections between encoder and decoder
- Implements global residual learning

ARCHITECTURE OVERVIEW:
┌─────────────────────────────────────────────────────────────┐
│ Input (B, 3, 128, 128) + Noise Level σ ∈ [0, 1]            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
            ┌─────────────────┐
            │ Noise Embedding │ σ → (B, 128)
            └─────────────────┘
                     │
                     ▼
            ┌─────────────────┐
            │  Stem (3→32)    │
            └────────┬────────┘
                     │
         ┌───────────▼──────────┐
         │    Encoder Path      │ Progressive downsampling
         │ ┌─────────────────┐  │ 32 → 64 → 128 channels
         │ │  DownBlock x3   │  │ Collect skip connections
         │ └─────────────────┘  │
         └───────────┬──────────┘
                     │
              ┌──────▼───────┐
              │  Bottleneck  │ 256 channels
              │ Conv→Attn→Conv│ 16x16 self-attention
              └──────┬───────┘
                     │
         ┌───────────▼──────────┐
         │    Decoder Path      │ Progressive upsampling
         │ ┌─────────────────┐  │ 128 → 64 → 32 channels
         │ │   UpBlock x3    │  │ Use skip connections
         │ └─────────────────┘  │
         └───────────┬──────────┘
                     │
            ┌────────▼────────┐
            │  Head (32→3)    │
            └────────┬────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │ Global Residual       │ output = clamp(input + residual, 0, 1)
         └───────────┬───────────┘
                     │
                     ▼
         Output (B, 3, 128, 128)

KEY DESIGN DECISIONS explained in this module.
"""

import torch
import torch.nn as nn

from .blocks import ConvBlock, SelfAttention
from .decoder import UpBlock
from .embeddings import NoiseEmbedding
from .encoder import DownBlock


class ProgressiveUNet(nn.Module):
    """Progressive UNet for noise-level-conditioned image denoising.

    A compact UNet designed for 128x128 RGB images with ~3M parameters,
    optimized for training on 4,000-image datasets with RTX 5080 (16 GB VRAM).

    ARCHITECTURE HIGHLIGHTS:
    - 3-stage encoder/decoder with symmetric skip connections (UNet)
    - Channel progression: [32, 64, 128], bottleneck: 256
    - FiLM conditioning at every ConvBlock (noise-adaptive processing)
    - Sinusoidal noise level embedding (64-dim) + MLP (128-dim)
    - Self-attention at 16x16 bottleneck (captures global context)
    - Global residual learning (predicts correction, not direct output)
    - GroupNorm + SiLU throughout (stable, smooth training)
    - Strided conv for downsampling, ConvTranspose2d for upsampling

    WHY GLOBAL RESIDUAL LEARNING:
    - Network predicts: output = input + residual
    - Easier to learn small corrections than full reconstruction
    - Identity mapping when residual=0 (safe initialization)
    - Commonly used in ResNet, denoising, super-resolution

    WHY NOISE CONDITIONING (FiLM):
    - Different noise levels require different processing strategies
    - Light noise: preserve details, subtle corrections
    - Heavy noise: aggressive smoothing, structural recovery
    - FiLM allows network to adapt at every layer based on σ

    WHY THIS CHANNEL PROGRESSION (32, 64, 128, 256):
    - Balances parameter count (~3M) with representational capacity
    - Early layers: fewer channels, high resolution (spatial details)
    - Deep layers: more channels, low resolution (semantic features)
    - Standard pattern in efficient architectures

    WHY ATTENTION ONLY AT BOTTLENECK:
    - Bottleneck: 16x16 = 256 tokens (computationally feasible)
    - Earlier: 64x64 = 4096 tokens (16x more expensive!)
    - Bottleneck sees entire image context (largest receptive field)
    - Most beneficial for global structure understanding

    Args:
        in_channels: Number of input/output image channels (3 for RGB).
        base_channels: Base channel count, multiplied at each stage (default 32).
        embed_dim: Noise embedding dimension for FiLM conditioning (default 128).
        channel_mults: Channel multipliers for each encoder/decoder stage.
                       Default (1, 2, 4) gives channels [32, 64, 128].
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        embed_dim: int = 128,
        channel_mults: tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__()

        self.embed_dim = embed_dim

        # Calculate channel counts for each stage
        # Default: [32*1, 32*2, 32*4] = [32, 64, 128]
        channels = [base_channels * m for m in channel_mults]

        # ─── Noise Embedding ───────────────────────────────────────────────
        # Maps scalar σ ∈ [0,1] to learned embedding (B, 128)
        # Used for FiLM conditioning at every ConvBlock
        self.noise_embed = NoiseEmbedding(
            sinusoidal_dim=64,  # Sinusoidal encoding dimension
            embed_dim=embed_dim,  # Final embedding dimension
        )

        # ─── Stem ──────────────────────────────────────────────────────────
        # Initial convolution: RGB image → feature maps
        # WHY 3x3 conv: Standard receptive field for initial feature extraction
        # WHY padding=1: Preserves spatial dimensions (128x128 → 128x128)
        # (B, 3, 128, 128) → (B, 32, 128, 128)
        self.stem = nn.Conv2d(
            in_channels, channels[0], kernel_size=3, padding=1
        )

        # ─── Encoder ───────────────────────────────────────────────────────
        # Progressive downsampling: 128x128 → 64x64 → 32x32 → 16x16
        # Channel expansion: 32 → 64 → 128
        # Each block produces a skip connection for the decoder
        self.encoder_blocks = nn.ModuleList()
        enc_in_channels = channels[0]  # Start with 32 channels
        for ch in channels:  # [32, 64, 128]
            self.encoder_blocks.append(
                DownBlock(enc_in_channels, ch, embed_dim)
            )
            enc_in_channels = ch  # Update for next stage

        # After encoder: (B, 128, 16, 16) for 128x128 input

        # ─── Bottleneck ────────────────────────────────────────────────────
        # Deepest point of the network: highest abstraction, smallest spatial size
        # WHY 2x channels: More capacity at bottleneck (128 → 256)
        # WHY self-attention here: 16x16 = 256 tokens (manageable complexity)
        bottleneck_channels = channels[-1] * 2  # 128 * 2 = 256

        # Conv → Attention → Conv sandwich
        # WHY this pattern: Conv provides local context, attention provides global
        self.bottleneck_conv1 = ConvBlock(
            channels[-1], bottleneck_channels, embed_dim
        )
        self.bottleneck_attn = SelfAttention(
            bottleneck_channels, num_heads=4
        )
        self.bottleneck_conv2 = ConvBlock(
            bottleneck_channels, bottleneck_channels, embed_dim
        )

        # ─── Decoder ───────────────────────────────────────────────────────
        # Progressive upsampling: 16x16 → 32x32 → 64x64 → 128x128
        # Channel reduction: 256 → 128 → 64 → 32
        # Uses skip connections from encoder (symmetric UNet)
        self.decoder_blocks = nn.ModuleList()
        dec_in_channels = bottleneck_channels  # Start with 256
        for ch in reversed(channels):  # [128, 64, 32]
            # Each UpBlock: upsample, concatenate skip, refine
            # skip_channels = ch because skip comes from DownBlock with ch channels
            self.decoder_blocks.append(
                UpBlock(dec_in_channels, ch, ch, embed_dim)
            )
            dec_in_channels = ch  # Update for next stage

        # After decoder: (B, 32, 128, 128)

        # ─── Output Head ───────────────────────────────────────────────────
        # Final projection: feature maps → RGB image
        # WHY 1x1 conv: Pointwise projection, no spatial mixing
        # WHY kernel_size=1: Pure channel mixing (like a fully connected layer per pixel)
        # (B, 32, 128, 128) → (B, 3, 128, 128)
        self.head = nn.Conv2d(channels[0], in_channels, kernel_size=1)

        # No final activation: residual can be positive or negative
        # Clamping is applied after adding to input

    def forward(
        self, x: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Denoise a noisy image conditioned on the noise level.

        FORWARD PASS PIPELINE:
        1. Embed noise level σ into high-dimensional vector
        2. Pass image through stem convolution
        3. Encoder: downsample progressively, collect skip connections
        4. Bottleneck: apply self-attention for global context
        5. Decoder: upsample progressively, use skip connections
        6. Head: project to RGB image
        7. Global residual: add predicted correction to input, clamp to [0,1]

        WHY GLOBAL RESIDUAL:
        - Noisy image already contains most information
        - Network only needs to predict small correction
        - Easier optimization: residual can be zero (identity)
        - Faster convergence: starts from reasonable initialization

        WHY CLAMP TO [0,1]:
        - Ensures valid image range (no negative pixels)
        - Matches training data distribution
        - Prevents numerical instability

        Args:
            x: Noisy input image (B, C, H, W) in [0, 1].
               Example: (4, 3, 128, 128)
               H and W must be divisible by 2^(num_stages) = 8 for 3 stages.
            sigma: Noise level (B,) or (B, 1) in [0, 1].
                   Example: [0.1, 0.4, 0.7, 1.0]
                   0.1 = light noise, 1.0 = extreme noise

        Returns:
            Denoised image (B, C, H, W) clamped to [0, 1].
            Example: (4, 3, 128, 128)
        """
        # ═══ Store Input for Global Residual ═══════════════════════════════
        # We'll add the predicted residual to this at the end
        x_input = x  # (B, 3, H, W)

        # ═══ Noise Embedding ═══════════════════════════════════════════════
        # Map scalar σ to learned embedding used for FiLM conditioning
        # (B,) or (B, 1) → (B, embed_dim)
        noise_emb = self.noise_embed(sigma)  # (B, 128)

        # ═══ Stem ══════════════════════════════════════════════════════════
        # Initial feature extraction
        # (B, 3, H, W) → (B, 32, H, W)
        h = self.stem(x)  # (B, 32, 128, 128)

        # ═══ Encoder ═══════════════════════════════════════════════════════
        # Progressive downsampling with skip connection collection
        # Each block: ConvBlock → ConvBlock → Skip → Downsample
        skips = []  # Will store skip connections in encoder order
        for encoder_block in self.encoder_blocks:
            skip, h = encoder_block(h, noise_emb)
            skips.append(skip)  # Save for decoder

        # After 3 encoder stages:
        # Stage 1: 128x128x32  → skip(128x128x32),  down(64x64x32)
        # Stage 2: 64x64x32    → skip(64x64x64),    down(32x32x64)
        # Stage 3: 32x32x64    → skip(32x32x128),   down(16x16x128)
        # Result: h = (B, 128, 16, 16)

        # ═══ Bottleneck ════════════════════════════════════════════════════
        # Deepest, most abstract representation with global self-attention
        # (B, 128, 16, 16) → (B, 256, 16, 16)
        h = self.bottleneck_conv1(h, noise_emb)  # (B, 256, 16, 16)
        h = self.bottleneck_attn(h)  # Self-attention captures global context
        h = self.bottleneck_conv2(h, noise_emb)  # (B, 256, 16, 16)

        # ═══ Decoder ═══════════════════════════════════════════════════════
        # Progressive upsampling with skip connection fusion
        # Use skip connections in REVERSE order (most recent first)
        # Each block: Upsample → Concatenate Skip → ConvBlock → ConvBlock
        for decoder_block, skip in zip(
            self.decoder_blocks, reversed(skips)
        ):
            h = decoder_block(h, skip, noise_emb)

        # After 3 decoder stages:
        # Stage 1: 16x16x256 + skip(32x32x128) → 32x32x128
        # Stage 2: 32x32x128 + skip(64x64x64)  → 64x64x64
        # Stage 3: 64x64x64  + skip(128x128x32) → 128x128x32
        # Result: h = (B, 32, 128, 128)

        # ═══ Output Head ═══════════════════════════════════════════════════
        # Project feature maps to RGB space
        # (B, 32, H, W) → (B, 3, H, W)
        residual = self.head(h)  # (B, 3, 128, 128)

        # ═══ Global Residual Connection ════════════════════════════════════
        # WHY residual learning: Network predicts correction, not final image
        # Easier to learn: "how to fix" rather than "what it should be"
        output = x_input + residual

        # WHY clamp: Ensure valid image range [0, 1]
        output = output.clamp(0.0, 1.0)

        return output  # (B, 3, 128, 128)


def create_model(
    in_channels: int = 3,
    base_channels: int = 32,
    embed_dim: int = 128,
    channel_mults: tuple[int, ...] = (1, 2, 4),
) -> ProgressiveUNet:
    """Factory function to create a ProgressiveUNet model.

    This is a convenience function that encapsulates model creation with
    sensible defaults for the target use case.

    DEFAULT CONFIGURATION:
    - ~3.1M parameters (efficient for 4,000-image datasets)
    - Designed for 128x128 RGB images
    - Optimized for RTX 5080 (16 GB VRAM)
    - Fast training: ~22 minutes for 200 epochs estimated

    WHY THIS CONFIGURATION:
    - base_channels=32: Balances capacity vs efficiency
    - channel_mults=(1,2,4): Standard progression for 3-stage UNet
    - embed_dim=128: Sufficient for noise conditioning without bloat

    Args:
        in_channels: Number of image channels (3 for RGB, 1 for grayscale).
        base_channels: Base feature channel count (multiplied by channel_mults).
        embed_dim: Noise embedding dimension for FiLM conditioning.
        channel_mults: Channel multipliers for each encoder/decoder stage.

    Returns:
        Initialized ProgressiveUNet model ready for training.

    Example:
        >>> model = create_model()
        >>> print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
        Parameters: 3,103,043
    """
    return ProgressiveUNet(
        in_channels=in_channels,
        base_channels=base_channels,
        embed_dim=embed_dim,
        channel_mults=channel_mults,
    )
