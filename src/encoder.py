"""Encoder blocks for the Progressive UNet architecture.

This module contains the DownBlock class, which implements the encoder path
of the UNet. The encoder progressively downsamples the input image while
increasing the channel count, extracting hierarchical features.

WHY SEPARATE ENCODER MODULE:
- Encoder has distinct responsibility: progressive downsampling + feature extraction
- Clean separation from decoder (upsampling) logic
- Easier to understand, test, and modify independently
- Follows single responsibility principle

ENCODER ARCHITECTURE PATTERN:
Input (H, W, C_in) -> ConvBlock -> ConvBlock -> Skip Connection
                                             ↓
                                        Downsample (stride=2)
                                             ↓
                                    Output (H/2, W/2, C_out)

The skip connection is captured BEFORE downsampling and sent to the decoder.
"""

import torch
import torch.nn as nn

from .blocks import ConvBlock


class DownBlock(nn.Module):
    """Encoder block: two noise-conditioned ConvBlocks + strided downsampling.

    This block implements one stage of the UNet encoder path:
    1. Apply two ConvBlocks to extract features (noise-conditioned)
    2. Save features for skip connection (before downsampling)
    3. Downsample using strided convolution

    WHY TWO ConvBlocks:
    - First block: transition from previous channel count to new channel count
    - Second block: refine features at the new channel count
    - Two layers provide more expressive power than one
    - Standard pattern in ResNet, UNet, etc.

    WHY STRIDED CONVOLUTION for downsampling:
    - Learnable downsampling (vs fixed pooling like MaxPool)
    - Preserves more information than max/average pooling
    - Stride=2 halves spatial dimensions: H -> H/2, W -> W/2
    - More parameter-efficient than separate pooling layer

    WHY SKIP CONNECTION BEFORE DOWNSAMPLING:
    - Skip needs high-resolution features (before downsampling)
    - Decoder combines skip (high-res) with upsampled (low-res) features
    - This preserves fine-grained spatial details lost during downsampling
    - Core principle of UNet: "what to encode" vs "what to downsample"

    PROGRESSIVE ENCODING EXAMPLE (3 stages):
    - Stage 1: 128x128x32  -> 64x64x32   (skip: 128x128x32)
    - Stage 2: 64x64x32    -> 32x32x64   (skip: 64x64x64)
    - Stage 3: 32x32x64    -> 16x16x128  (skip: 32x32x128)

    Args:
        in_channels: Number of input channels.
                     Example: 32 from previous stage
        out_channels: Number of output channels after ConvBlocks.
                      Example: 64 for next stage
        embed_dim: Noise embedding dimension for FiLM conditioning (default 128).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int = 128,
    ):
        super().__init__()

        # First ConvBlock: transition from in_channels to out_channels
        # Also applies FiLM conditioning based on noise level
        self.conv1 = ConvBlock(in_channels, out_channels, embed_dim)

        # Second ConvBlock: refine features at out_channels
        # Input and output have same number of channels (out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels, embed_dim)

        # Downsampling via strided convolution
        # WHY stride=2: Halves spatial dimensions (H, W) -> (H/2, W/2)
        # WHY kernel_size=3, padding=1: Standard 3x3 conv that preserves patterns
        # Learnable downsampling is more flexible than fixed pooling
        self.downsample = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=2, padding=1
        )

    def forward(
        self, x: torch.Tensor, noise_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through encoder block.

        Processing pipeline:
        1. Apply first ConvBlock (noise-conditioned)
        2. Apply second ConvBlock (noise-conditioned)
        3. Save features as skip connection (high-resolution)
        4. Downsample for next stage (low-resolution)

        WHY RETURN BOTH SKIP AND DOWNSAMPLED:
        - skip: High-resolution features for decoder (preserves details)
        - down: Low-resolution features for next encoder stage (abstracts patterns)
        - Decoder will combine skip with upsampled features (multi-scale fusion)

        Args:
            x: Input features of shape (B, C_in, H, W).
               Example: (4, 32, 128, 128) = batch of 4, 32 channels, 128x128
            noise_emb: Noise embedding of shape (B, embed_dim).
                       Example: (4, 128) for FiLM conditioning

        Returns:
            Tuple containing:
            - skip: Features before downsampling (B, C_out, H, W).
                    Example: (4, 64, 128, 128) - sent to decoder
            - down: Downsampled features (B, C_out, H//2, W//2).
                    Example: (4, 64, 64, 64) - fed to next encoder stage
        """
        # Step 1: First convolution block (channel transition + feature extraction)
        # Handles in_channels -> out_channels transition
        h = self.conv1(x, noise_emb)  # (B, C_out, H, W)

        # Step 2: Second convolution block (feature refinement)
        # Operates at out_channels -> out_channels
        h = self.conv2(h, noise_emb)  # (B, C_out, H, W)

        # Step 3: Save high-resolution features for skip connection
        # These will be sent to the corresponding decoder block
        # CRITICAL: We save BEFORE downsampling to preserve spatial detail
        skip = h  # (B, C_out, H, W)

        # Step 4: Downsample for next encoder stage
        # Reduces spatial dimensions by factor of 2 (stride=2)
        # Channel count stays the same (C_out)
        down = self.downsample(h)  # (B, C_out, H//2, W//2)

        # Return both: skip goes to decoder, down goes to next encoder stage
        return skip, down
