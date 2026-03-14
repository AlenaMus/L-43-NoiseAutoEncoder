"""Evaluation metrics for image denoising quality assessment.

This module provides standard metrics for quantifying denoising performance:
- PSNR (Peak Signal-to-Noise Ratio): Pixel-level accuracy
- SSIM (Structural Similarity Index): Perceptual quality
- Parameter counting: Model complexity analysis

WHY THIS MODULE EXISTS:
- Separates evaluation from training/inference code
- Provides standardized metric implementations
- Enables consistent benchmarking across experiments
- Utility functions for model analysis

METRIC INTERPRETATION:
Both PSNR and SSIM should be computed on test data (never seen during training)
to assess true generalization performance.
"""

import torch
import torch.nn as nn


def compute_psnr(
    predicted: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute PSNR (Peak Signal-to-Noise Ratio) in decibels.

    PSNR is a pixel-level quality metric based on Mean Squared Error (MSE):
        PSNR = 10 * log10(data_range² / MSE)

    WHY PSNR:
    - Standard metric in image processing (widely reported in papers)
    - Objective, deterministic measure
    - Easy to interpret: higher dB = better quality
    - Related to MSE but on logarithmic scale (matches human perception better)

    PSNR INTERPRETATION:
    - 20-25 dB: Low quality, visible artifacts
    - 25-30 dB: Moderate quality, acceptable for some applications
    - 30-35 dB: Good quality, hard to distinguish from original
    - 35-40 dB: Very good quality, minimal perceptual difference
    - 40+ dB: Excellent quality, nearly identical to original

    WHY LOGARITHMIC SCALE:
    - Matches human perception (Weber-Fechner law)
    - Compresses large MSE range to manageable dB values
    - Standard in signal processing (SNR, PSNR, etc.)

    LIMITATIONS:
    - Pixel-wise comparison doesn't capture perceptual quality
    - Two images with same PSNR can look very different
    - Doesn't account for structural similarity or human vision
    - Use with SSIM for comprehensive evaluation

    RELATIONSHIP TO MSE:
    - MSE = mean((predicted - target)²)
    - PSNR = 10 * log10(1 / MSE)  (for data_range=1.0)
    - Lower MSE → Higher PSNR (inverse relationship)

    Args:
        predicted: Denoised image tensor (B, C, H, W).
                  Output from denoising model.
        target: Clean (ground truth) image tensor (B, C, H, W).
                Reference image for comparison.
        data_range: Maximum pixel value (1.0 for normalized images, 255 for uint8).
                    Default 1.0 for images in [0, 1].

    Returns:
        Mean PSNR in dB across the batch (float).
        Higher is better: 40+ dB is excellent, <25 dB is poor.

    Example:
        >>> pred = model(noisy_images, sigma)
        >>> psnr = compute_psnr(pred, clean_images)
        >>> print(f"PSNR: {psnr:.2f} dB")
        PSNR: 32.45 dB
    """
    # ═══ Compute MSE Per Image ═════════════════════════════════════════════
    # Mean squared error across channels and spatial dimensions
    # Keep batch dimension to compute per-image PSNR
    # dim=[1, 2, 3] = average over (C, H, W), keep (B,)
    mse = torch.mean((predicted - target) ** 2, dim=[1, 2, 3])  # (B,)

    # ═══ Compute PSNR Per Image ════════════════════════════════════════════
    # PSNR = 10 * log10(max_value² / MSE)
    # Add epsilon to avoid log(0) when MSE is exactly zero (perfect match)
    psnr_vals = 10.0 * torch.log10(data_range**2 / (mse + 1e-10))  # (B,)

    # ═══ Return Mean PSNR Across Batch ═════════════════════════════════════
    # Convert to Python float for easy logging
    return psnr_vals.mean().item()


def compute_ssim(
    predicted: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
) -> float:
    """Compute SSIM (Structural Similarity Index Measure).

    SSIM is a perceptual quality metric that considers luminance, contrast,
    and structure, providing a better match to human visual perception than
    pixel-wise metrics like PSNR.

    WHY SSIM:
    - Models human visual system (better than MSE/PSNR)
    - Considers structure, not just pixel differences
    - Captures perceptual quality: contrast, edges, textures
    - Widely used in image quality assessment

    SSIM INTERPRETATION:
    - Range: [0, 1] (technically [-1, 1], but [0, 1] for images)
    - 0.0: No similarity (completely different)
    - 0.5-0.7: Low similarity (visible differences)
    - 0.7-0.9: Moderate similarity (acceptable quality)
    - 0.9-0.95: High similarity (good quality)
    - 0.95-1.0: Very high similarity (excellent quality)
    - 1.0: Perfect similarity (identical images)

    TYPICAL VALUES FOR DENOISING:
    - Light noise (σ=0.1): SSIM > 0.95 (should be easy)
    - Moderate noise (σ=0.4): SSIM ~0.85-0.92 (challenging)
    - Heavy noise (σ=0.7): SSIM ~0.75-0.85 (difficult)
    - Extreme noise (σ=1.0): SSIM ~0.65-0.75 (very difficult)

    IMPLEMENTATION NOTE:
    This is a simplified SSIM using average pooling as the window function.
    For rigorous evaluation or research, consider using:
        torchmetrics.StructuralSimilarityIndexMeasure
    which implements the full SSIM specification with Gaussian windows.

    WHY SIMPLIFIED VERSION:
    - No external dependencies (just PyTorch)
    - Fast computation during training
    - Sufficient for model development and comparison
    - Closely approximates full SSIM

    Args:
        predicted: Denoised image (B, C, H, W) in [0, 1].
        target: Clean image (B, C, H, W) in [0, 1].
        window_size: Size of local window for SSIM computation (default 11).
                    Larger = more global, smaller = more local.
                    11 is standard from original SSIM paper.

    Returns:
        Mean SSIM value (float) in [0, 1].
        Higher is better: 1.0 = perfect, <0.7 = poor.

    Example:
        >>> pred = model(noisy_images, sigma)
        >>> ssim = compute_ssim(pred, clean_images)
        >>> print(f"SSIM: {ssim:.4f}")
        SSIM: 0.9234
    """
    # SSIM constants (from original Wang et al. 2004 paper)
    # C1 and C2 stabilize division when means or variances are small
    C1 = 0.01**2  # (K1 * L)^2, K1=0.01, L=1.0 for [0,1] range
    C2 = 0.03**2  # (K2 * L)^2, K2=0.03, L=1.0

    pad = window_size // 2  # Padding to preserve spatial dimensions
    avg = nn.functional.avg_pool2d  # Local averaging (approximates Gaussian)

    # ═══ Compute Local Means ═══════════════════════════════════════════════
    # μx, μy: Average pixel intensities in local windows
    mu_x = avg(predicted, window_size, stride=1, padding=pad)
    mu_y = avg(target, window_size, stride=1, padding=pad)

    # ═══ Compute Local Variances and Covariance ════════════════════════════
    # Variance: Var(X) = E[X²] - E[X]²
    # Covariance: Cov(X,Y) = E[XY] - E[X]E[Y]
    sigma_x_sq = avg(predicted**2, window_size, stride=1, padding=pad) - mu_x**2
    sigma_y_sq = avg(target**2, window_size, stride=1, padding=pad) - mu_y**2
    sigma_xy = avg(predicted * target, window_size, stride=1, padding=pad) - mu_x * mu_y

    # ═══ Compute SSIM Formula ══════════════════════════════════════════════
    # SSIM = [(2*μx*μy + C1) * (2*σxy + C2)] /
    #        [(μx² + μy² + C1) * (σx² + σy² + C2)]
    #
    # Numerator: Combines luminance (means) and structure (covariance)
    # Denominator: Normalizes by local statistics
    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x**2 + mu_y**2 + C1) * (sigma_x_sq + sigma_y_sq + C2)

    # Compute SSIM map (per-pixel SSIM values)
    # Add small epsilon for numerical stability (shouldn't be needed with C1, C2)
    ssim_map = numerator / (denominator + 1e-8)

    # ═══ Return Mean SSIM ══════════════════════════════════════════════════
    # Average across all pixels, channels, and batch
    # Convert to Python float for easy logging
    return ssim_map.mean().item()


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch model.

    WHY THIS MATTERS:
    - Model complexity indicator: More parameters ≈ more capacity
    - Memory footprint: Each float32 param = 4 bytes
    - Overfitting risk: More params can overfit on small datasets
    - Training cost: More params = longer training time
    - Inference cost: More params = slower inference

    PARAMETER BUDGET GUIDELINES:
    - Small dataset (<5k images): 1-5M parameters
    - Medium dataset (5k-50k): 5-20M parameters
    - Large dataset (>50k): 20M+ parameters
    - For reference: ResNet-50 has ~25M params, ViT-Base has ~86M

    THIS MODEL (default config):
    - ~3.1M parameters
    - Suitable for 4,000-image datasets
    - Efficient training on consumer GPUs
    - Good balance: capacity vs overfitting risk

    MEMORY CALCULATION:
    - Parameters: count * 4 bytes (float32)
    - Gradients: count * 4 bytes (stored during backward)
    - Optimizer state (Adam): count * 8 bytes (momentum + variance)
    - Total training memory: ~16 bytes per parameter
    - Example: 3M params ≈ 48 MB for just the model weights

    Args:
        model: PyTorch model (nn.Module).

    Returns:
        Total number of trainable parameters (int).

    Example:
        >>> model = create_model()
        >>> num_params = count_parameters(model)
        >>> print(f"Parameters: {num_params:,}")
        Parameters: 3,103,043
        >>> print(f"Memory: ~{num_params * 4 / 1e6:.1f} MB")
        Memory: ~12.4 MB
    """
    # Sum the number of elements in each trainable parameter tensor
    # p.numel() = number of elements in tensor p
    # requires_grad=True identifies trainable parameters
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
