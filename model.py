"""Progressive UNet Denoising Autoencoder -- Compact Version.

A noise-level-conditioned UNet for image denoising, designed for:
- 128x128 RGB images
- ~3M parameters (efficient for 4,000-image datasets)
- RTX 5080 (16 GB VRAM)
- Training in under 6 hours (estimated ~22 minutes for 200 epochs)

Architecture highlights:
- 3-stage encoder/decoder with skip connections (UNet)
- Channel widths: [32, 64, 128], bottleneck: 256
- FiLM conditioning (scale + shift) on noise level at every conv block
- Sinusoidal noise level embedding (dim=64) + MLP (output dim=128)
- Self-attention at the 16x16 bottleneck (256 tokens)
- Global residual learning (predicts noise residual, not clean image)
- GroupNorm(8) + SiLU throughout
- Strided conv for downsampling, ConvTranspose2d for upsampling

Reference: See ARCHITECTURE.md for full design rationale and specification.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Noise Level Embedding
# ---------------------------------------------------------------------------


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal positional embedding for noise level conditioning.

    Maps a scalar sigma to a high-dimensional vector using sinusoidal
    functions at multiple frequencies, following Vaswani et al. (2017)
    and Ho et al. (2020).

    Args:
        dim: Output embedding dimension (must be even).
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        assert dim % 2 == 0, "Embedding dimension must be even."
        self.dim = dim

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        """Compute sinusoidal embedding.

        Args:
            sigma: Noise level tensor of shape (B,) or (B, 1).

        Returns:
            Embedding of shape (B, dim).
        """
        if sigma.dim() == 2:
            sigma = sigma.squeeze(-1)  # (B, 1) -> (B,)

        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=sigma.device, dtype=torch.float32)
            / half_dim
        )  # (half_dim,)

        # Multiply by 1000 to spread sigma values across frequency range
        angles = sigma.unsqueeze(-1) * frequencies.unsqueeze(0) * 1000.0

        return torch.cat([angles.sin(), angles.cos()], dim=-1)  # (B, dim)


class NoiseEmbedding(nn.Module):
    """Full noise level embedding: sinusoidal encoding + 2-layer MLP.

    Maps a scalar noise level sigma to a learned embedding vector.

    Args:
        sinusoidal_dim: Dimension of the sinusoidal encoding (default 64).
        embed_dim: Final embedding dimension (default 128).
    """

    def __init__(self, sinusoidal_dim: int = 64, embed_dim: int = 128):
        super().__init__()
        self.sinusoidal = SinusoidalEmbedding(sinusoidal_dim)
        self.mlp = nn.Sequential(
            nn.Linear(sinusoidal_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        """Embed noise level.

        Args:
            sigma: (B,) or (B, 1) noise level in [0, 1].

        Returns:
            (B, embed_dim) noise embedding.
        """
        return self.mlp(self.sinusoidal(sigma))


# ---------------------------------------------------------------------------
# Core Building Blocks
# ---------------------------------------------------------------------------


class ConvBlock(nn.Module):
    """Convolution block with FiLM noise conditioning.

    Architecture: Conv3x3 -> GroupNorm -> FiLM(noise_emb) -> SiLU

    FiLM (Feature-wise Linear Modulation) applies learned per-channel
    scale and shift to normalized features, conditioned on the noise
    level embedding:
        h = norm(conv(x))
        h = h * (1 + scale) + shift
        h = silu(h)

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        embed_dim: Dimension of noise embedding for FiLM conditioning.
        num_groups: Number of groups for GroupNorm.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int = 128,
        num_groups: int = 8,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.norm = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.SiLU()

        # FiLM: project noise embedding to scale and shift parameters
        self.film = nn.Linear(embed_dim, out_channels * 2)

    def forward(
        self, x: torch.Tensor, noise_emb: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with FiLM conditioning.

        Args:
            x: Feature map of shape (B, C_in, H, W).
            noise_emb: Noise embedding of shape (B, embed_dim).

        Returns:
            Output feature map of shape (B, C_out, H, W).
        """
        h = self.conv(x)                       # (B, C_out, H, W)
        h = self.norm(h)                       # (B, C_out, H, W)

        # FiLM conditioning: scale and shift
        scale_shift = self.film(noise_emb)     # (B, 2 * C_out)
        scale, shift = scale_shift.chunk(2, dim=1)
        scale = scale[:, :, None, None]        # (B, C_out, 1, 1)
        shift = shift[:, :, None, None]        # (B, C_out, 1, 1)
        h = h * (1.0 + scale) + shift          # FiLM modulation

        h = self.act(h)                        # (B, C_out, H, W)
        return h


class SelfAttention(nn.Module):
    """Multi-head self-attention for 2D feature maps.

    Flattens spatial dimensions to a sequence, applies multi-head
    attention, and reshapes back. Includes a residual connection.

    Designed for use at the bottleneck only (e.g., 16x16 = 256 tokens).

    Args:
        channels: Number of input/output channels.
        num_heads: Number of attention heads.
    """

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to 2D feature map.

        Args:
            x: Feature map (B, C, H, W).

        Returns:
            Attention-refined feature map (B, C, H, W) with residual.
        """
        B, C, H, W = x.shape
        h = self.norm(x)

        # Flatten spatial dims: (B, C, H, W) -> (B, H*W, C)
        h = h.reshape(B, C, H * W).permute(0, 2, 1)

        # Self-attention
        attn_out, _ = self.attention(h, h, h)  # (B, H*W, C)

        # Reshape back: (B, H*W, C) -> (B, C, H, W)
        attn_out = attn_out.permute(0, 2, 1).reshape(B, C, H, W)

        return x + attn_out  # residual connection


# ---------------------------------------------------------------------------
# Encoder / Decoder Blocks
# ---------------------------------------------------------------------------


class DownBlock(nn.Module):
    """Encoder block: two ConvBlocks followed by strided conv downsampling.

    The skip connection is taken BEFORE downsampling.

    Args:
        in_channels: Input channels.
        out_channels: Output channels after the ConvBlocks.
        embed_dim: Noise embedding dimension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        embed_dim: int = 128,
    ):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, out_channels, embed_dim)
        self.conv2 = ConvBlock(out_channels, out_channels, embed_dim)
        self.downsample = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=2, padding=1
        )

    def forward(
        self, x: torch.Tensor, noise_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input features (B, C_in, H, W).
            noise_emb: Noise embedding (B, embed_dim).

        Returns:
            Tuple of:
              - skip: Features before downsampling (B, C_out, H, W)
              - down: Downsampled features (B, C_out, H//2, W//2)
        """
        h = self.conv1(x, noise_emb)           # (B, C_out, H, W)
        h = self.conv2(h, noise_emb)           # (B, C_out, H, W)
        skip = h                               # save for skip connection
        down = self.downsample(h)              # (B, C_out, H//2, W//2)
        return skip, down


class UpBlock(nn.Module):
    """Decoder block: upsample, concatenate skip, then two ConvBlocks.

    Args:
        in_channels: Channels from previous decoder stage (before upsample).
        skip_channels: Channels from the encoder skip connection.
        out_channels: Output channels after ConvBlocks.
        embed_dim: Noise embedding dimension.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        embed_dim: int = 128,
    ):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=2, stride=2
        )
        self.conv1 = ConvBlock(
            in_channels + skip_channels, out_channels, embed_dim
        )
        self.conv2 = ConvBlock(out_channels, out_channels, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        noise_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Features from previous decoder stage (B, C_in, H, W).
            skip: Encoder skip connection (B, C_skip, 2H, 2W).
            noise_emb: Noise embedding (B, embed_dim).

        Returns:
            Output features (B, C_out, 2H, 2W).
        """
        h = self.upsample(x)                  # (B, C_in, 2H, 2W)
        h = torch.cat([h, skip], dim=1)        # (B, C_in + C_skip, 2H, 2W)
        h = self.conv1(h, noise_emb)           # (B, C_out, 2H, 2W)
        h = self.conv2(h, noise_emb)           # (B, C_out, 2H, 2W)
        return h


# ---------------------------------------------------------------------------
# Complete Model
# ---------------------------------------------------------------------------


class ProgressiveUNet(nn.Module):
    """Progressive UNet for noise-level-conditioned image denoising.

    Compact design for 128x128 images with ~3M parameters.

    Architecture:
    - Stem: Conv3x3 to initial feature channels
    - Encoder: 3 DownBlocks (32 -> 64 -> 128)
    - Bottleneck: ConvBlock -> SelfAttention -> ConvBlock at 256 channels
    - Decoder: 3 UpBlocks with skip connections (128 -> 64 -> 32)
    - Head: Conv1x1 back to image channels
    - Global residual: output = clamp(input + predicted_residual, 0, 1)

    Noise conditioning: FiLM (scale + shift) at every ConvBlock, driven
    by a sinusoidal embedding of the noise level sigma.

    Args:
        in_channels: Number of input/output image channels (3 for RGB).
        base_channels: Base channel count (multiplied at each stage).
        embed_dim: Noise embedding dimension.
        channel_mults: Channel multipliers for each encoder/decoder stage.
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
        channels = [base_channels * m for m in channel_mults]
        # Default: channels = [32, 64, 128]

        # --- Noise embedding ---
        self.noise_embed = NoiseEmbedding(
            sinusoidal_dim=64, embed_dim=embed_dim
        )

        # --- Stem ---
        self.stem = nn.Conv2d(
            in_channels, channels[0], kernel_size=3, padding=1
        )

        # --- Encoder ---
        self.encoder_blocks = nn.ModuleList()
        enc_in_channels = channels[0]
        for ch in channels:
            self.encoder_blocks.append(
                DownBlock(enc_in_channels, ch, embed_dim)
            )
            enc_in_channels = ch

        # --- Bottleneck ---
        bottleneck_channels = channels[-1] * 2  # 256
        self.bottleneck_conv1 = ConvBlock(
            channels[-1], bottleneck_channels, embed_dim
        )
        self.bottleneck_attn = SelfAttention(
            bottleneck_channels, num_heads=4
        )
        self.bottleneck_conv2 = ConvBlock(
            bottleneck_channels, bottleneck_channels, embed_dim
        )

        # --- Decoder ---
        self.decoder_blocks = nn.ModuleList()
        dec_in_channels = bottleneck_channels
        for ch in reversed(channels):
            self.decoder_blocks.append(
                UpBlock(dec_in_channels, ch, ch, embed_dim)
            )
            dec_in_channels = ch

        # --- Output head ---
        self.head = nn.Conv2d(channels[0], in_channels, kernel_size=1)

    def forward(
        self, x: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        """Denoise a noisy image conditioned on the noise level.

        Args:
            x: Noisy input image (B, C, H, W) in [0, 1].
               H and W must be divisible by 2^(num_stages) = 8 for 3 stages.
            sigma: Noise level (B,) or (B, 1) in [0, 1].

        Returns:
            Denoised image (B, C, H, W) clamped to [0, 1].
        """
        # Store input for global residual connection
        x_input = x

        # Compute noise embedding: (B,) -> (B, embed_dim)
        noise_emb = self.noise_embed(sigma)

        # Stem: (B, 3, H, W) -> (B, 32, H, W)
        h = self.stem(x)

        # Encoder: collect skip connections
        skips = []
        for encoder_block in self.encoder_blocks:
            skip, h = encoder_block(h, noise_emb)
            skips.append(skip)
        # After 3 encoder stages: h is (B, 128, H/8, W/8)
        # For 128x128 input: h is (B, 128, 16, 16)

        # Bottleneck: (B, 128, 16, 16) -> (B, 256, 16, 16)
        h = self.bottleneck_conv1(h, noise_emb)
        h = self.bottleneck_attn(h)
        h = self.bottleneck_conv2(h, noise_emb)

        # Decoder: use skip connections in reverse order
        for decoder_block, skip in zip(
            self.decoder_blocks, reversed(skips)
        ):
            h = decoder_block(h, skip, noise_emb)
        # After 3 decoder stages: h is (B, 32, H, W)

        # Output head: (B, 32, H, W) -> (B, 3, H, W)
        residual = self.head(h)

        # Global residual: the network predicts the correction to the input
        output = x_input + residual
        output = output.clamp(0.0, 1.0)

        return output


# ---------------------------------------------------------------------------
# Noise Module
# ---------------------------------------------------------------------------


class GaussianNoiseAdder:
    """Adds Gaussian noise to images with configurable sigma.

    The noise level sigma scales the standard deviation of zero-mean
    Gaussian noise added to images in [0, 1] range.

    Noise scale interpretation:
        sigma = 0.1  ->  Light noise, structure clearly visible
        sigma = 0.4  ->  Moderate noise, fine details obscured
        sigma = 0.7  ->  Heavy noise, significant corruption
        sigma = 1.0  ->  Extreme noise, signal ~= noise magnitude

    Args:
        noise_levels: List of sigma values to sample from during training.
        clamp_output: Whether to clamp the noisy image to [0, 1].
    """

    def __init__(
        self,
        noise_levels: Optional[list[float]] = None,
        clamp_output: bool = True,
    ):
        if noise_levels is None:
            noise_levels = [0.1, 0.4, 0.7, 1.0]
        self.noise_levels = noise_levels
        self.clamp_output = clamp_output

    def __call__(
        self,
        clean_image: torch.Tensor,
        sigma: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, float]:
        """Add Gaussian noise to a clean image.

        Args:
            clean_image: Clean image tensor of shape (C, H, W) or
                         (B, C, H, W) in [0, 1].
            sigma: Noise level. If None, randomly sampled from noise_levels.
            generator: Optional torch.Generator for reproducibility.

        Returns:
            Tuple of (noisy_image, sigma_used).
        """
        if sigma is None:
            idx = torch.randint(
                len(self.noise_levels), (1,), generator=generator
            ).item()
            sigma = self.noise_levels[idx]

        noise = torch.randn(
            clean_image.shape,
            dtype=clean_image.dtype,
            device=clean_image.device,
            generator=generator,
        )
        noisy_image = clean_image + sigma * noise

        if self.clamp_output:
            noisy_image = noisy_image.clamp(0.0, 1.0)

        return noisy_image, sigma


# ---------------------------------------------------------------------------
# Loss Function
# ---------------------------------------------------------------------------


class DenoisingLoss(nn.Module):
    """Combined L1 + SSIM loss for image denoising.

    L_total = l1_weight * L1(pred, target) + ssim_weight * (1 - SSIM(pred, target))

    L1 provides pixel-level accuracy while being less prone to blurriness
    than L2/MSE. SSIM adds structural and perceptual quality preservation.

    Args:
        l1_weight: Weight for the L1 loss component.
        ssim_weight: Weight for the (1 - SSIM) loss component.
    """

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.2):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

    def _ssim(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        window_size: int = 11,
        C1: float = 0.01**2,
        C2: float = 0.03**2,
    ) -> torch.Tensor:
        """Compute SSIM without external dependencies.

        Uses average pooling as the window function. For production use,
        consider torchmetrics.StructuralSimilarityIndexMeasure instead.

        Args:
            predicted: Predicted image (B, C, H, W) in [0, 1].
            target: Target image (B, C, H, W) in [0, 1].
            window_size: Size of the averaging window.
            C1: Stability constant for luminance.
            C2: Stability constant for contrast.

        Returns:
            Mean SSIM value (scalar tensor).
        """
        pad = window_size // 2
        avg = nn.functional.avg_pool2d

        mu_x = avg(predicted, window_size, stride=1, padding=pad)
        mu_y = avg(target, window_size, stride=1, padding=pad)

        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x_sq = avg(predicted ** 2, window_size, stride=1, padding=pad) - mu_x_sq
        sigma_y_sq = avg(target ** 2, window_size, stride=1, padding=pad) - mu_y_sq
        sigma_xy = avg(predicted * target, window_size, stride=1, padding=pad) - mu_xy

        numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
        denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)

        ssim_map = numerator / (denominator + 1e-8)
        return ssim_map.mean()

    def forward(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute composite L1 + SSIM loss.

        Args:
            predicted: Denoised image (B, C, H, W) in [0, 1].
            target: Clean image (B, C, H, W) in [0, 1].

        Returns:
            Scalar loss tensor.
        """
        l1_loss = nn.functional.l1_loss(predicted, target)
        ssim_val = self._ssim(predicted, target)
        ssim_loss = 1.0 - ssim_val

        return self.l1_weight * l1_loss + self.ssim_weight * ssim_loss


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------


def compute_psnr(
    predicted: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute PSNR (Peak Signal-to-Noise Ratio).

    PSNR = 10 * log10(data_range^2 / MSE)

    Args:
        predicted: Denoised image (B, C, H, W).
        target: Clean image (B, C, H, W).
        data_range: Maximum pixel value (1.0 for normalized images).

    Returns:
        Mean PSNR in dB across the batch.
    """
    mse = torch.mean((predicted - target) ** 2, dim=[1, 2, 3])  # (B,)
    psnr_vals = 10.0 * torch.log10(data_range**2 / (mse + 1e-10))
    return psnr_vals.mean().item()


def compute_ssim(
    predicted: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
) -> float:
    """Compute SSIM (Structural Similarity Index Measure).

    A simplified SSIM computation. For rigorous evaluation, use
    torchmetrics.StructuralSimilarityIndexMeasure.

    Args:
        predicted: Denoised image (B, C, H, W) in [0, 1].
        target: Clean image (B, C, H, W) in [0, 1].
        window_size: Averaging window size.

    Returns:
        Mean SSIM value.
    """
    C1 = 0.01**2
    C2 = 0.03**2
    pad = window_size // 2
    avg = nn.functional.avg_pool2d

    mu_x = avg(predicted, window_size, stride=1, padding=pad)
    mu_y = avg(target, window_size, stride=1, padding=pad)

    sigma_x_sq = avg(predicted**2, window_size, stride=1, padding=pad) - mu_x**2
    sigma_y_sq = avg(target**2, window_size, stride=1, padding=pad) - mu_y**2
    sigma_xy = avg(predicted * target, window_size, stride=1, padding=pad) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x**2 + mu_y**2 + C1) * (sigma_x_sq + sigma_y_sq + C2)

    ssim_map = numerator / (denominator + 1e-8)
    return ssim_map.mean().item()


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(
    in_channels: int = 3,
    base_channels: int = 32,
    embed_dim: int = 128,
    channel_mults: tuple[int, ...] = (1, 2, 4),
) -> ProgressiveUNet:
    """Create a compact ProgressiveUNet with the given configuration.

    Default configuration yields ~3.1M parameters, suitable for
    4,000-image datasets on RTX 5080.

    Args:
        in_channels: Image channels (3 for RGB).
        base_channels: Base feature channel count.
        embed_dim: Noise embedding dimension.
        channel_mults: Channel multipliers per stage.

    Returns:
        Initialized ProgressiveUNet model.
    """
    return ProgressiveUNet(
        in_channels=in_channels,
        base_channels=base_channels,
        embed_dim=embed_dim,
        channel_mults=channel_mults,
    )


# ---------------------------------------------------------------------------
# Main: Verification
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # Verify the model builds and runs correctly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = create_model().to(device)
    num_params = count_parameters(model)
    print(f"Total trainable parameters: {num_params:,}")

    # Test forward pass with a dummy batch
    batch_size = 4
    x = torch.randn(batch_size, 3, 128, 128, device=device).clamp(0, 1)
    sigma = torch.tensor([0.1, 0.4, 0.7, 1.0], device=device)

    with torch.no_grad():
        output = model(x, sigma)

    print(f"Input shape:  {x.shape}")
    print(f"Sigma shape:  {sigma.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # Test noise adder
    noise_adder = GaussianNoiseAdder()
    clean = torch.rand(3, 128, 128)
    noisy, sigma_used = noise_adder(clean, sigma=0.4)
    print(f"\nNoise adder test:")
    print(f"  Clean range:  [{clean.min():.4f}, {clean.max():.4f}]")
    print(f"  Noisy range:  [{noisy.min():.4f}, {noisy.max():.4f}]")
    print(f"  Sigma used:   {sigma_used}")

    # Test loss function
    criterion = DenoisingLoss(l1_weight=1.0, ssim_weight=0.2)
    pred = torch.rand(4, 3, 128, 128)
    target = torch.rand(4, 3, 128, 128)
    loss = criterion(pred, target)
    print(f"\nLoss test: {loss.item():.6f}")

    # Test metrics
    psnr_val = compute_psnr(pred, target)
    ssim_val = compute_ssim(pred, target)
    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")

    print("\nAll checks passed.")
