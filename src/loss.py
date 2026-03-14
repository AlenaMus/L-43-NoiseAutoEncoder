"""Loss functions for image denoising.

This module contains the composite loss function used to train the denoising
model, combining pixel-level and perceptual quality metrics.

WHY THIS MODULE EXISTS:
- Encapsulates loss computation logic
- Combines multiple objectives (L1 + SSIM)
- Provides configurable weighting between loss components
- Separates loss definition from model/training code

LOSS DESIGN PHILOSOPHY:
The optimal loss for image denoising balances:
1. Pixel accuracy: L1 or L2 distance to ground truth
2. Perceptual quality: Structural similarity, texture preservation
3. Computational efficiency: Fast to compute during training

This module implements L1 + SSIM, a proven combination.
"""

import torch
import torch.nn as nn


class DenoisingLoss(nn.Module):
    """Combined L1 + SSIM loss for image denoising.

    Computes a weighted combination of:
    - L1 loss: Mean absolute error (pixel-level accuracy)
    - SSIM loss: 1 - SSIM (structural similarity, perceptual quality)

    Total loss: L_total = l1_weight * L1 + ssim_weight * (1 - SSIM)

    WHY L1 OVER L2 (MSE):
    - Less prone to blurry outputs: L2 heavily penalizes outliers
    - L1 encourages median prediction, L2 encourages mean prediction
    - L1 is more robust to outliers in noise distribution
    - Empirically better perceptual quality for image tasks
    - L1 optimization: argmin E[|x - y|] = median(x)
    - L2 optimization: argmin E[(x - y)^2] = mean(x)

    WHY ADD SSIM:
    - L1 alone can miss perceptual quality (structure, contrast)
    - SSIM measures structural similarity, not just pixel differences
    - SSIM is based on human visual perception
    - Encourages preservation of edges, textures, patterns
    - Complements L1: L1 for accuracy, SSIM for quality

    WHY (1 - SSIM) AS LOSS:
    - SSIM range: [0, 1], where 1 = perfect similarity
    - Loss should be 0 when perfect, positive otherwise
    - (1 - SSIM) range: [0, 1], where 0 = perfect
    - Compatible with L1 which is also positive

    WEIGHTING RATIONALE (default: l1_weight=1.0, ssim_weight=0.2):
    - L1 is primary objective (pixel accuracy)
    - SSIM is secondary (perceptual refinement)
    - Ratio 5:1 balances both without SSIM dominating
    - Empirically tuned for good results across datasets

    Args:
        l1_weight: Weight for the L1 loss component (default 1.0).
                   Increase for more pixel-accurate results.
        ssim_weight: Weight for the (1 - SSIM) loss component (default 0.2).
                     Increase for more perceptually pleasing results.
    """

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.2):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

        # Validate weights
        assert l1_weight >= 0, "L1 weight must be non-negative"
        assert ssim_weight >= 0, "SSIM weight must be non-negative"
        assert l1_weight + ssim_weight > 0, "At least one weight must be positive"

    def _ssim(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        window_size: int = 11,
        C1: float = 0.01**2,
        C2: float = 0.03**2,
    ) -> torch.Tensor:
        """Compute SSIM (Structural Similarity Index Measure).

        SSIM measures perceived quality based on three components:
        1. Luminance: Mean pixel intensities
        2. Contrast: Standard deviations
        3. Structure: Correlation coefficient

        Formula:
            SSIM(x, y) = [l(x,y)^α * c(x,y)^β * s(x,y)^γ]
            With α=β=γ=1:
            SSIM = [(2*μx*μy + C1) * (2*σxy + C2)] /
                   [(μx² + μy² + C1) * (σx² + σy² + C2)]

        WHY WINDOW-BASED:
        - Computes SSIM locally in sliding windows
        - Captures local structure (not just global statistics)
        - More aligned with human perception (local quality assessment)
        - window_size=11 is standard (balances locality vs smoothness)

        WHY AVERAGE POOLING AS WINDOW:
        - Simple, differentiable, efficient
        - Approximates Gaussian window (standard in SSIM literature)
        - For production, consider torchmetrics.StructuralSimilarityIndexMeasure
        - This implementation prioritizes simplicity and no external dependencies

        WHY C1 AND C2 CONSTANTS:
        - Stability: Prevent division by zero when μ or σ are small
        - C1 = (0.01 * data_range)^2: Stabilizes luminance comparison
        - C2 = (0.03 * data_range)^2: Stabilizes contrast comparison
        - Standard values from original SSIM paper (Wang et al. 2004)

        Args:
            predicted: Predicted image (B, C, H, W) in [0, 1].
            target: Target (ground truth) image (B, C, H, W) in [0, 1].
            window_size: Size of the sliding window (default 11).
                        Larger = more global, smaller = more local.
            C1: Stability constant for luminance comparison.
            C2: Stability constant for contrast/structure comparison.

        Returns:
            Mean SSIM value (scalar tensor) in [0, 1].
            1.0 = perfect similarity, 0.0 = no similarity.
        """
        # Convenience alias for average pooling
        pad = window_size // 2  # Padding to preserve spatial dimensions
        avg = nn.functional.avg_pool2d

        # ═══ Compute Local Means (Luminance) ═══════════════════════════════
        # μx and μy: Average pixel values in local windows
        mu_x = avg(predicted, window_size, stride=1, padding=pad)
        mu_y = avg(target, window_size, stride=1, padding=pad)

        # Pre-compute squares for efficiency
        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y

        # ═══ Compute Local Variances and Covariance ════════════════════════
        # σx²: Variance of predicted image
        # σy²: Variance of target image
        # σxy: Covariance between predicted and target
        # Formula: Var(X) = E[X²] - E[X]²
        sigma_x_sq = avg(predicted ** 2, window_size, stride=1, padding=pad) - mu_x_sq
        sigma_y_sq = avg(target ** 2, window_size, stride=1, padding=pad) - mu_y_sq
        sigma_xy = avg(predicted * target, window_size, stride=1, padding=pad) - mu_xy

        # ═══ Compute SSIM Formula ══════════════════════════════════════════
        # Numerator: (2*μx*μy + C1) * (2*σxy + C2)
        # Combines luminance and structure comparisons
        numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)

        # Denominator: (μx² + μy² + C1) * (σx² + σy² + C2)
        # Normalizes by local statistics
        denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)

        # SSIM map: per-pixel SSIM values
        # Add small epsilon for numerical stability (shouldn't be needed with C1, C2)
        ssim_map = numerator / (denominator + 1e-8)

        # Return mean SSIM across all pixels and channels
        return ssim_map.mean()

    def forward(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Compute composite L1 + SSIM loss.

        Pipeline:
        1. Compute L1 loss: mean absolute error
        2. Compute SSIM: structural similarity
        3. Compute SSIM loss: 1 - SSIM (converts to loss)
        4. Combine: l1_weight * L1 + ssim_weight * (1 - SSIM)

        WHY THIS COMBINATION:
        - L1: Ensures pixel-level accuracy (close to ground truth)
        - SSIM: Ensures perceptual quality (preserves structure)
        - Together: Accurate AND visually pleasing results

        Args:
            predicted: Denoised image (B, C, H, W) in [0, 1].
                      Output from the denoising model.
            target: Clean (ground truth) image (B, C, H, W) in [0, 1].
                   The target we're trying to recover.

        Returns:
            Scalar loss tensor (single value to minimize).
            Lower is better: 0 = perfect match.

        Example:
            >>> criterion = DenoisingLoss(l1_weight=1.0, ssim_weight=0.2)
            >>> pred = model(noisy_images, sigma)
            >>> loss = criterion(pred, clean_images)
            >>> loss.backward()  # Backpropagate
        """
        # ═══ Compute L1 Loss ═══════════════════════════════════════════════
        # Mean absolute error across all pixels, channels, and batch
        # Range: [0, ∞), where 0 = perfect match
        l1_loss = nn.functional.l1_loss(predicted, target)

        # ═══ Compute SSIM ══════════════════════════════════════════════════
        # Structural similarity index
        # Range: [0, 1], where 1 = perfect similarity
        ssim_val = self._ssim(predicted, target)

        # ═══ Convert SSIM to Loss ══════════════════════════════════════════
        # SSIM is a similarity (higher is better)
        # We need a loss (lower is better)
        # (1 - SSIM) range: [0, 1], where 0 = perfect
        ssim_loss = 1.0 - ssim_val

        # ═══ Combine Losses ════════════════════════════════════════════════
        # Weighted sum of L1 and SSIM losses
        # Default: 1.0 * L1 + 0.2 * (1 - SSIM)
        total_loss = self.l1_weight * l1_loss + self.ssim_weight * ssim_loss

        return total_loss
