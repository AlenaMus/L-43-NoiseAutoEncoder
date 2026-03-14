"""Gaussian noise addition module for training data augmentation.

This module provides functionality to add controlled Gaussian noise to clean
images during training. Noise augmentation is essential for training robust
denoising models.

WHY THIS MODULE EXISTS:
- Training data augmentation: Create noisy/clean pairs from clean images
- Noise level control: Systematic variation of noise intensity
- Reproducibility: Support for seeded random generation
- Encapsulation: Clean API for noise addition logic

NOISE AUGMENTATION STRATEGY:
- Sample noise level σ from predefined levels or use specified value
- Add Gaussian noise: noisy = clean + σ * N(0, 1)
- Optionally clamp to [0, 1] to maintain valid image range

This is used during training to create synthetic noisy images from clean data.
"""

from typing import Optional

import torch


class GaussianNoiseAdder:
    """Adds Gaussian noise to images with configurable noise levels.

    This class implements a simple but effective noise model for training
    denoising networks:
        noisy_image = clean_image + sigma * gaussian_noise

    WHY GAUSSIAN NOISE:
    - Natural noise model: Many real-world noise sources are Gaussian
    - Well-studied: Standard assumption in signal processing
    - Tractable: Simple to generate and reason about
    - Effective: Models show good transfer to other noise types

    WHY MULTIPLE NOISE LEVELS:
    - Trains model to handle varying noise intensities
    - Prevents overfitting to single noise level
    - Enables curriculum learning: start with easy (low noise), progress to hard
    - Realistic: Real-world noise levels vary across images/conditions

    NOISE LEVEL INTERPRETATION (sigma values):
    - σ = 0.1: Light noise (SNR ~20 dB)
                Structure clearly visible, fine details obscured
                Example: Slight sensor noise in good lighting
    - σ = 0.4: Moderate noise (SNR ~8 dB)
                Structure visible, significant detail loss
                Example: Low-light photography, compressed images
    - σ = 0.7: Heavy noise (SNR ~3 dB)
                Structure barely visible, heavy corruption
                Example: Extreme low-light, high ISO settings
    - σ = 1.0: Extreme noise (SNR ~0 dB)
                Signal magnitude ~= noise magnitude
                Example: Worst-case scenarios, stress testing

    WHY CLAMP OUTPUT:
    - Maintains valid image range [0, 1]
    - Prevents numerical issues in model training
    - Matches expected data distribution
    - Can be disabled for research purposes (see unbiased noise)

    Args:
        noise_levels: List of sigma values to sample from during training.
                      Default: [0.1, 0.4, 0.7, 1.0] covers light to extreme noise.
        clamp_output: Whether to clamp noisy image to [0, 1] (default True).
                      Set to False for unbiased noise (research use).
    """

    def __init__(
        self,
        noise_levels: Optional[list[float]] = None,
        clamp_output: bool = True,
    ):
        # Use default noise levels if not specified
        # These span a wide range from light to extreme corruption
        if noise_levels is None:
            noise_levels = [0.1, 0.4, 0.7, 1.0]

        self.noise_levels = noise_levels
        self.clamp_output = clamp_output

        # Validate noise levels
        for sigma in noise_levels:
            assert sigma >= 0, f"Noise level must be non-negative, got {sigma}"

    def __call__(
        self,
        clean_image: torch.Tensor,
        sigma: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, float]:
        """Add Gaussian noise to a clean image.

        NOISE ADDITION ALGORITHM:
        1. Select noise level sigma (random from list or specified)
        2. Generate Gaussian noise: N(0, 1) with same shape as image
        3. Scale noise by sigma: sigma * N(0, 1)
        4. Add to clean image: noisy = clean + sigma * noise
        5. Optionally clamp to [0, 1]

        WHY THIS WORKS:
        - Zero-mean noise: Expected value of noisy image = clean image
        - Sigma controls magnitude: Larger sigma -> more corruption
        - Independent noise: Each pixel gets independent random value
        - Additive model: Preserves underlying structure (with enough SNR)

        TRAINING USAGE:
        >>> noise_adder = GaussianNoiseAdder()
        >>> for clean_batch in dataloader:
        >>>     noisy_batch, sigma = noise_adder(clean_batch)
        >>>     # sigma is scalar (same noise level for entire batch)
        >>>     # Or apply per-image:
        >>>     for clean_img in clean_batch:
        >>>         noisy_img, sigma = noise_adder(clean_img)

        INFERENCE USAGE (specific noise level):
        >>> noisy, _ = noise_adder(clean_image, sigma=0.4)

        Args:
            clean_image: Clean image tensor of shape (C, H, W) or (B, C, H, W).
                         Values should be in [0, 1] for standard use.
                         Example: (3, 128, 128) for single RGB image
            sigma: Noise level (standard deviation of Gaussian noise).
                   If None, randomly sampled from self.noise_levels.
                   If provided, must be non-negative float.
            generator: Optional torch.Generator for reproducible randomness.
                       Useful for debugging and testing.
                       Example: generator = torch.Generator().manual_seed(42)

        Returns:
            Tuple of:
            - noisy_image: Image with added noise, same shape as input.
                          Clamped to [0, 1] if clamp_output=True.
            - sigma_used: The noise level that was applied (float).
                         Useful when sigma=None (random selection).

        Example:
            >>> clean = torch.rand(3, 128, 128)  # Clean image
            >>> noise_adder = GaussianNoiseAdder(noise_levels=[0.1, 0.5])
            >>> noisy, sigma = noise_adder(clean)
            >>> print(f"Applied noise level: {sigma}")  # Either 0.1 or 0.5
        """
        # ═══ Step 1: Select Noise Level ════════════════════════════════════
        if sigma is None:
            # Randomly sample from predefined noise levels
            # WHY random: Creates diverse training examples
            idx = torch.randint(
                len(self.noise_levels),
                (1,),
                generator=generator
            ).item()
            sigma = self.noise_levels[idx]
        else:
            # Use provided sigma
            assert sigma >= 0, f"Sigma must be non-negative, got {sigma}"

        # ═══ Step 2: Generate Gaussian Noise ═══════════════════════════════
        # Sample from standard normal distribution N(0, 1)
        # WHY same shape: One noise value per pixel
        # WHY same dtype/device: Ensures compatibility for addition
        noise = torch.randn(
            clean_image.shape,
            dtype=clean_image.dtype,
            device=clean_image.device,
            generator=generator,
        )

        # ═══ Step 3: Add Scaled Noise to Clean Image ═══════════════════════
        # noisy = clean + sigma * N(0, 1)
        # WHY additive: Simple, mathematically tractable, effective
        # sigma acts as noise magnitude: larger sigma -> more corruption
        noisy_image = clean_image + sigma * noise

        # ═══ Step 4: Clamp to Valid Range (Optional) ═══════════════════════
        if self.clamp_output:
            # WHY clamp: Ensures valid image values [0, 1]
            # Some pixels may go outside [0, 1] due to noise
            # Clamping prevents numerical issues and matches training distribution
            noisy_image = noisy_image.clamp(0.0, 1.0)

            # NOTE: Clamping introduces bias (truncated Gaussian)
            # For unbiased noise, set clamp_output=False
            # But clamping is standard practice for image denoising

        # Return both noisy image and the sigma that was used
        # Sigma is needed to condition the denoising model
        return noisy_image, sigma
