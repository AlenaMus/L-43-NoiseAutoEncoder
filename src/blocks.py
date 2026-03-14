"""Core building blocks for the Progressive UNet architecture.

This module contains the fundamental components that make up the encoder, decoder,
and bottleneck of the UNet:
- ConvBlock: Noise-conditioned convolution with FiLM modulation
- SelfAttention: Multi-head attention for long-range dependencies

WHY THESE BLOCKS ARE GROUPED TOGETHER:
- Both are reusable primitives used throughout the entire network
- ConvBlock is used in every encoder/decoder stage and the bottleneck
- SelfAttention is used only in the bottleneck but follows similar patterns
- They share common design principles: normalization, residual connections, etc.

DESIGN PHILOSOPHY:
- Small, composable units that can be combined flexibly
- Each block has a single, clear responsibility
- Noise conditioning is integrated at the lowest level (ConvBlock)
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Convolution block with FiLM (Feature-wise Linear Modulation) noise conditioning.

    ARCHITECTURE: Conv3x3 -> GroupNorm -> FiLM(noise_emb) -> SiLU

    This is the fundamental building block of the Progressive UNet. It applies:
    1. Convolution: Spatial feature extraction
    2. GroupNorm: Normalization for stable training
    3. FiLM: Noise-conditioned modulation (scale + shift)
    4. SiLU: Smooth nonlinear activation

    WHY FiLM (Feature-wise Linear Modulation):
    - Allows the network to adapt its behavior based on noise level
    - More flexible than concatenation (which just adds channels)
    - Proven effective in conditional image generation (StyleGAN, diffusion models)
    - Formula: h = h * (1 + scale(noise_emb)) + shift(noise_emb)
    - Each channel can be modulated differently based on noise level

    WHY GroupNorm OVER BatchNorm:
    - Batch size invariant: works well with small batches
    - No dependency on batch statistics: more stable for inference
    - Groups=8 is standard (balances between LayerNorm and InstanceNorm)
    - BatchNorm can be unstable with varying noise levels per sample

    WHY SiLU (Swish) ACTIVATION:
    - Smooth everywhere: better gradient flow than ReLU
    - Self-gated: x * sigmoid(x) - balances identity and nonlinearity
    - Empirically better performance than ReLU in modern architectures
    - Non-monotonic: can model more complex functions

    WHY Conv3x3:
    - Standard receptive field (local features)
    - Padding=1 preserves spatial dimensions
    - Bias=False because GroupNorm has learnable bias/scale

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        embed_dim: Dimension of noise embedding for FiLM conditioning (default 128).
        num_groups: Number of groups for GroupNorm (default 8).
                    Must divide out_channels evenly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int = 128,
        num_groups: int = 8,
    ):
        super().__init__()

        # Spatial convolution: 3x3 kernel, padding=1 to preserve spatial size
        # bias=False because GroupNorm has its own learnable affine parameters
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )

        # GroupNorm: normalizes across groups of channels
        # More stable than BatchNorm for varying batch sizes and noise levels
        self.norm = nn.GroupNorm(num_groups, out_channels)

        # SiLU (Swish): smooth, self-gated activation
        # f(x) = x * sigmoid(x)
        self.act = nn.SiLU()

        # FiLM projection: noise_emb -> (scale, shift) for each channel
        # Output: 2 * out_channels (first half = scale, second half = shift)
        # This is a fully connected layer that learns how to modulate features
        # based on the noise level
        self.film = nn.Linear(embed_dim, out_channels * 2)

    def forward(
        self, x: torch.Tensor, noise_emb: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with FiLM noise conditioning.

        Processing pipeline:
        1. Convolution: Extract spatial features
        2. Normalization: Stabilize feature magnitudes
        3. FiLM conditioning: Modulate features based on noise level
        4. Activation: Apply nonlinearity

        WHY THIS ORDER:
        - Conv first: extract features
        - Norm before FiLM: ensures consistent scale for modulation
        - FiLM before activation: modulation affects the linear features
        - Activation last: introduces nonlinearity after conditioning

        Args:
            x: Feature map of shape (B, C_in, H, W).
               Example: (4, 32, 64, 64) = batch of 4, 32 channels, 64x64 spatial
            noise_emb: Noise embedding of shape (B, embed_dim).
                       Example: (4, 128) = batch of 4, 128-dim embeddings

        Returns:
            Output feature map of shape (B, C_out, H, W).
            Spatial dimensions preserved due to padding=1.
        """
        # Step 1: Apply convolution
        h = self.conv(x)  # (B, C_out, H, W)

        # Step 2: Normalize features (per group)
        h = self.norm(h)  # (B, C_out, H, W)

        # Step 3: FiLM conditioning - adapt features based on noise level
        # Project noise embedding to scale and shift parameters
        scale_shift = self.film(noise_emb)  # (B, 2 * C_out)

        # Split into scale and shift (each has C_out dimensions)
        scale, shift = scale_shift.chunk(2, dim=1)  # Each: (B, C_out)

        # Reshape for broadcasting: (B, C_out) -> (B, C_out, 1, 1)
        # This allows per-channel modulation across all spatial locations
        scale = scale[:, :, None, None]  # (B, C_out, 1, 1)
        shift = shift[:, :, None, None]  # (B, C_out, 1, 1)

        # Apply FiLM modulation: h * (1 + scale) + shift
        # Why (1 + scale): Keeps identity when scale=0 (stable initialization)
        # This is a learned, noise-dependent affine transformation
        h = h * (1.0 + scale) + shift  # (B, C_out, H, W)

        # Step 4: Apply activation function
        h = self.act(h)  # (B, C_out, H, W)

        return h


class SelfAttention(nn.Module):
    """Multi-head self-attention for 2D feature maps.

    Applies self-attention across spatial locations to capture long-range
    dependencies. Flattens spatial dimensions to a sequence, applies
    multi-head attention, and reshapes back to 2D.

    WHY ATTENTION AT THE BOTTLENECK:
    - Bottleneck has smallest spatial size (16x16 = 256 tokens)
    - Attention is O(N^2) in sequence length - too expensive at higher resolutions
    - At bottleneck, receptive field covers entire image
    - Helps model global structure and relationships

    WHY MULTI-HEAD:
    - Different heads can attend to different patterns
    - Head 1 might focus on edges, head 2 on textures, etc.
    - More expressive than single-head attention
    - num_heads=4 is a good balance (not too many, not too few)

    WHY GroupNorm BEFORE ATTENTION:
    - Normalizes features to stable range
    - Improves attention score computation (softmax stability)
    - Consistent with ConvBlock design

    WHY RESIDUAL CONNECTION:
    - Allows gradient flow directly from output to input
    - Attention can learn to "do nothing" if not helpful (output = input)
    - Stabilizes training of deep networks
    - Formula: output = input + attention(norm(input))

    DESIGN NOTE - Only used at bottleneck:
    - 16x16 spatial size = 256 tokens (manageable)
    - Earlier stages (64x64, 128x128) would be too expensive
    - 64x64 = 4096 tokens = 16x more computation than 16x16

    Args:
        channels: Number of input/output channels. Must be divisible by num_heads.
        num_heads: Number of attention heads (default 4).
                   Each head has dimension = channels // num_heads.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        assert channels % num_heads == 0, (
            f"channels ({channels}) must be divisible by num_heads ({num_heads})"
        )

        self.channels = channels
        self.num_heads = num_heads

        # Normalization before attention (consistent with ConvBlock)
        self.norm = nn.GroupNorm(8, channels)

        # PyTorch's built-in multi-head attention
        # batch_first=True: expects input as (B, N, C) instead of (N, B, C)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to 2D feature map with residual connection.

        Processing pipeline:
        1. Normalize features
        2. Reshape 2D map to sequence: (B, C, H, W) -> (B, H*W, C)
        3. Apply multi-head self-attention
        4. Reshape back to 2D: (B, H*W, C) -> (B, C, H, W)
        5. Add residual connection

        WHY THIS WORKS:
        - Each spatial location becomes a "token" in the sequence
        - Attention computes pairwise relationships between all locations
        - Location (h1, w1) can "attend to" location (h2, w2)
        - This captures long-range spatial dependencies

        Args:
            x: Feature map of shape (B, C, H, W).
               Example at bottleneck: (4, 256, 16, 16)

        Returns:
            Attention-refined feature map (B, C, H, W) with residual connection.
            Output has same shape as input (residual design).
        """
        B, C, H, W = x.shape

        # Step 1: Normalize features
        h = self.norm(x)  # (B, C, H, W)

        # Step 2: Reshape to sequence format for attention
        # (B, C, H, W) -> (B, C, H*W) -> (B, H*W, C)
        # Each spatial location becomes a token
        h = h.reshape(B, C, H * W).permute(0, 2, 1)  # (B, H*W, C)

        # Step 3: Apply self-attention
        # Query, Key, Value all come from the same input (self-attention)
        # attn_weights are discarded (we only need the output)
        attn_out, _ = self.attention(h, h, h)  # (B, H*W, C)

        # Step 4: Reshape back to 2D feature map
        # (B, H*W, C) -> (B, C, H*W) -> (B, C, H, W)
        attn_out = attn_out.permute(0, 2, 1).reshape(B, C, H, W)

        # Step 5: Add residual connection (skip connection)
        # Allows identity mapping if attention isn't helpful
        return x + attn_out  # (B, C, H, W)
