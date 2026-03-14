"""Decoder blocks for the Progressive UNet architecture.

This module contains the UpBlock class, which implements the decoder path
of the UNet. The decoder progressively upsamples features while decreasing
the channel count, reconstructing the output image at full resolution.

WHY SEPARATE DECODER MODULE:
- Decoder has distinct responsibility: progressive upsampling + reconstruction
- Clean separation from encoder (downsampling) logic
- Symmetric to encoder but with opposite operations
- Follows single responsibility principle

DECODER ARCHITECTURE PATTERN:
Input (H, W, C_in) -> Upsample (2x) -> Concatenate with Skip (2H, 2W, C_skip)
                                                    ↓
                                              ConvBlock -> ConvBlock
                                                    ↓
                                           Output (2H, 2W, C_out)

The skip connection from the encoder is concatenated AFTER upsampling,
combining low-resolution abstract features with high-resolution details.
"""

import torch
import torch.nn as nn

from .blocks import ConvBlock


class UpBlock(nn.Module):
    """Decoder block: upsample, concatenate skip connection, then two ConvBlocks.

    This block implements one stage of the UNet decoder path:
    1. Upsample input features (2x spatial resolution)
    2. Concatenate with skip connection from encoder
    3. Apply two ConvBlocks to fuse and refine features

    WHY UPSAMPLE FIRST, THEN CONCATENATE:
    - Upsampled features have same resolution as skip connection
    - Concatenation happens at matching spatial dimensions
    - Combines abstract (upsampled) + detailed (skip) information

    WHY ConvTranspose2d for upsampling:
    - Learnable upsampling (vs fixed interpolation)
    - kernel_size=2, stride=2: doubles spatial dimensions exactly
    - More parameter-efficient than Conv + Interpolate
    - Commonly used in UNet, GAN, and diffusion architectures

    WHY CONCATENATE (not add) skip connections:
    - Preserves both low-res and high-res information
    - Network learns how to fuse them via subsequent ConvBlocks
    - Addition would force same channel count and lose flexibility
    - Concatenation: more parameters but more expressive

    WHY TWO ConvBlocks AFTER CONCATENATION:
    - First block: fuse upsampled + skip features, reduce channel count
    - Second block: refine fused features
    - Two layers provide expressive power to learn optimal fusion

    PROGRESSIVE DECODING EXAMPLE (3 stages):
    - Stage 1: 16x16x256 + skip(32x32x128) -> 32x32x128
    - Stage 2: 32x32x128 + skip(64x64x64)  -> 64x64x64
    - Stage 3: 64x64x64  + skip(128x128x32) -> 128x128x32

    Args:
        in_channels: Channels from previous decoder stage (before upsample).
                     Example: 256 from bottleneck
        skip_channels: Channels from the encoder skip connection.
                       Example: 128 from corresponding encoder stage
        out_channels: Output channels after ConvBlocks.
                      Example: 128 for next stage
        embed_dim: Noise embedding dimension for FiLM conditioning (default 128).
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        embed_dim: int = 128,
    ):
        super().__init__()

        # Upsampling via transposed convolution
        # WHY ConvTranspose2d: Learnable upsampling (better than fixed interpolation)
        # kernel_size=2, stride=2: Exactly doubles spatial dimensions
        # in_channels -> in_channels: Channel count stays the same during upsample
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=2, stride=2
        )

        # First ConvBlock: fuse upsampled + skip features
        # Input: concatenated features (in_channels + skip_channels)
        # Output: out_channels (reduces total channel count)
        # This learns how to optimally combine abstract + detailed features
        self.conv1 = ConvBlock(
            in_channels + skip_channels, out_channels, embed_dim
        )

        # Second ConvBlock: refine fused features
        # Input and output have same number of channels (out_channels)
        # Adds more expressive power for feature refinement
        self.conv2 = ConvBlock(out_channels, out_channels, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        noise_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through decoder block.

        Processing pipeline:
        1. Upsample input features (2x spatial resolution)
        2. Concatenate with skip connection from encoder
        3. Apply first ConvBlock (fuse features, reduce channels)
        4. Apply second ConvBlock (refine features)

        WHY THIS ORDER:
        - Upsample first: match spatial resolution with skip
        - Concatenate: combine complementary information
        - ConvBlocks: learn optimal fusion and refinement

        DIMENSIONAL FLOW EXAMPLE:
        - x: (B, 256, 16, 16) from previous decoder stage
        - Upsample: (B, 256, 32, 32)
        - skip: (B, 128, 32, 32) from encoder
        - Concat: (B, 384, 32, 32) = 256 + 128
        - Conv1: (B, 128, 32, 32) fuses and reduces channels
        - Conv2: (B, 128, 32, 32) refines features

        Args:
            x: Features from previous decoder stage (B, C_in, H, W).
               Example: (4, 256, 16, 16) from bottleneck or previous decoder
            skip: Encoder skip connection (B, C_skip, 2H, 2W).
                  Example: (4, 128, 32, 32) from corresponding encoder stage
                  Note: skip has 2x spatial resolution of x
            noise_emb: Noise embedding (B, embed_dim).
                       Example: (4, 128) for FiLM conditioning

        Returns:
            Output features (B, C_out, 2H, 2W).
            Example: (4, 128, 32, 32) - ready for next decoder stage
            Spatial resolution matches skip connection (high-res).
        """
        # Step 1: Upsample input features (double spatial dimensions)
        # Uses learnable transposed convolution
        # (B, C_in, H, W) -> (B, C_in, 2H, 2W)
        h = self.upsample(x)  # Example: (4, 256, 16, 16) -> (4, 256, 32, 32)

        # Step 2: Concatenate upsampled features with skip connection
        # WHY concatenate on channel dimension (dim=1):
        # - Spatial dimensions already match (both are 2H, 2W)
        # - Combine abstract (h) + detailed (skip) features
        # - Network learns how to fuse them in subsequent ConvBlocks
        h = torch.cat([h, skip], dim=1)  # (B, C_in + C_skip, 2H, 2W)
        # Example: (4, 256, 32, 32) + (4, 128, 32, 32) -> (4, 384, 32, 32)

        # Step 3: First convolution block (fusion + channel reduction)
        # Combines concatenated features and reduces to target channel count
        # FiLM conditioning adapts processing based on noise level
        h = self.conv1(h, noise_emb)  # (B, C_out, 2H, 2W)
        # Example: (4, 384, 32, 32) -> (4, 128, 32, 32)

        # Step 4: Second convolution block (feature refinement)
        # Refines fused features at the target channel count
        # Adds more expressive power for optimal reconstruction
        h = self.conv2(h, noise_emb)  # (B, C_out, 2H, 2W)
        # Example: (4, 128, 32, 32) -> (4, 128, 32, 32)

        return h
