"""Evaluation and visualisation for the Progressive UNet denoising model.

Generates:
- training_results/loss_curve.png       — train/val loss over epochs
- training_results/error_metrics.png    — PSNR and SSIM over epochs / per noise level
- training_results/confusion_matrix.png — MSE/PSNR heatmap (noise level × category)
- training_results/sample_outputs/      — side-by-side original/noisy/denoised images
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader

from .config import Config
from .metrics import compute_psnr, compute_ssim
from .model import ProgressiveUNet
from .noise import GaussianNoiseAdder


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """(C, H, W) float tensor in [0,1] → (H, W, C) uint8 numpy array."""
    arr = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (arr * 255).astype(np.uint8)


def _save_fig(fig: plt.Figure, path: str, dpi: int = 150) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# ── 1. Loss Curve ─────────────────────────────────────────────────────────────

def plot_loss_curve(history: dict, results_dir: str) -> None:
    """Plot train and validation loss over epochs."""
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    epochs = list(range(1, len(train_loss) + 1))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_loss, label="Train Loss", linewidth=2)
    ax.plot(epochs, val_loss, label="Val Loss", linewidth=2)

    # Mark best epoch
    best_epoch = history.get("best_epoch", 0)
    if best_epoch:
        ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.6, label=f"Best (ep {best_epoch})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    _save_fig(fig, os.path.join(results_dir, "loss_curve.png"))


# ── 2. Error Metrics ──────────────────────────────────────────────────────────

def plot_error_metrics(history: dict, results_dir: str) -> None:
    """Plot PSNR and SSIM over epochs and per noise level (bar chart)."""
    noise_keys = list(history["per_noise_level"].keys())
    epochs = list(range(1, len(history["val_psnr"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── PSNR over epochs (per noise level) ──
    ax = axes[0]
    for key in noise_keys:
        psnr_vals = history["per_noise_level"][key]["psnr"]
        ax.plot(epochs, psnr_vals, label=f"σ={key}", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Validation PSNR by Noise Level")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── SSIM over epochs (per noise level) ──
    ax = axes[1]
    for key in noise_keys:
        ssim_vals = history["per_noise_level"][key]["ssim"]
        ax.plot(epochs, ssim_vals, label=f"σ={key}", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SSIM")
    ax.set_title("Validation SSIM by Noise Level")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("Error Metrics Over Training", fontsize=13)
    fig.tight_layout()
    _save_fig(fig, os.path.join(results_dir, "error_metrics.png"))


# ── 3. Confusion / Performance Matrix ────────────────────────────────────────

def plot_performance_matrix(
    model: ProgressiveUNet,
    val_loader: DataLoader,
    noise_levels: list[float],
    device: torch.device,
    results_dir: str,
) -> None:
    """Heatmap of MSE and PSNR broken down by noise level × animal category."""
    model.eval()
    noise_adder = GaussianNoiseAdder(noise_levels=noise_levels)
    categories = ["cat", "dog"]

    # Accumulators: [noise_level][category] → [mse_vals]
    mse_data: dict[float, dict[str, list[float]]] = {
        s: {c: [] for c in categories} for s in noise_levels
    }

    with torch.no_grad():
        for sigma in noise_levels:
            for images, labels in val_loader:
                images = images.to(device)
                batch_size = images.size(0)
                noisy, _ = noise_adder(images, sigma=sigma)
                sigma_tensor = torch.full((batch_size,), sigma, device=device)
                denoised = model(noisy, sigma_tensor)

                # Per-image MSE
                mse_per_img = torch.mean((denoised - images) ** 2, dim=[1, 2, 3])
                for i, (mse_val, label) in enumerate(zip(mse_per_img.cpu().tolist(), labels)):
                    cat = label if label in categories else "dog"
                    mse_data[sigma][cat].append(mse_val)

    # Build MSE matrix (noise_levels × categories)
    mse_matrix = np.zeros((len(noise_levels), len(categories)))
    psnr_matrix = np.zeros((len(noise_levels), len(categories)))

    for i, sigma in enumerate(noise_levels):
        for j, cat in enumerate(categories):
            vals = mse_data[sigma][cat]
            if vals:
                mean_mse = float(np.mean(vals))
                mse_matrix[i, j] = mean_mse
                psnr_matrix[i, j] = 10.0 * np.log10(1.0 / (mean_mse + 1e-10))
            else:
                mse_matrix[i, j] = np.nan
                psnr_matrix[i, j] = np.nan

    row_labels = [f"σ={s}" for s in noise_levels]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(
        mse_matrix,
        annot=True, fmt=".4f",
        xticklabels=categories, yticklabels=row_labels,
        cmap="YlOrRd", ax=axes[0],
    )
    axes[0].set_title("MSE (lower is better)")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Noise Level")

    sns.heatmap(
        psnr_matrix,
        annot=True, fmt=".1f",
        xticklabels=categories, yticklabels=row_labels,
        cmap="YlGn", ax=axes[1],
    )
    axes[1].set_title("PSNR dB (higher is better)")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Noise Level")

    fig.suptitle("Performance Matrix: Noise Level × Category", fontsize=13)
    fig.tight_layout()
    _save_fig(fig, os.path.join(results_dir, "confusion_matrix.png"))


# ── 4. Sample Denoised Outputs ────────────────────────────────────────────────

def generate_sample_outputs(
    model: ProgressiveUNet,
    val_loader: DataLoader,
    noise_levels: list[float],
    device: torch.device,
    results_dir: str,
    num_samples: int = 4,
) -> None:
    """Save side-by-side (original / noisy / denoised) grids for each noise level."""
    model.eval()
    noise_adder = GaussianNoiseAdder(noise_levels=noise_levels)
    sample_dir = os.path.join(results_dir, "sample_outputs")
    os.makedirs(sample_dir, exist_ok=True)

    # Collect a fixed batch of validation images
    sample_images, sample_labels = next(iter(val_loader))
    sample_images = sample_images[:num_samples].to(device)
    sample_labels = sample_labels[:num_samples]

    for sigma in noise_levels:
        with torch.no_grad():
            noisy, _ = noise_adder(sample_images, sigma=sigma)
            sigma_tensor = torch.full((len(sample_images),), sigma, device=device)
            denoised = model(noisy, sigma_tensor)

        n = len(sample_images)
        fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        col_titles = ["Original", f"Noisy (σ={sigma})", "Denoised"]
        for col, title in enumerate(col_titles):
            axes[0, col].set_title(title, fontsize=11)

        for row in range(n):
            original_np = _tensor_to_numpy(sample_images[row])
            noisy_np = _tensor_to_numpy(noisy[row])
            denoised_np = _tensor_to_numpy(denoised[row])

            for col, img in enumerate([original_np, noisy_np, denoised_np]):
                axes[row, col].imshow(img)
                axes[row, col].axis("off")

            axes[row, 0].set_ylabel(
                sample_labels[row] if row < len(sample_labels) else "",
                rotation=0, labelpad=40, va="center", fontsize=9,
            )

        fig.suptitle(f"Sample Denoising — σ={sigma}", fontsize=13)
        fig.tight_layout()
        fname = f"samples_sigma_{sigma:.1f}.png".replace(".", "p")
        _save_fig(fig, os.path.join(sample_dir, fname))


# ── Main evaluate entry point ─────────────────────────────────────────────────

def evaluate(cfg: Config) -> None:
    """Run full evaluation pipeline: load model + history, produce all plots.

    Args:
        cfg: Loaded Config object.
    """
    from .data_loader import build_dataloaders
    from .train import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = cfg.evaluation.results_dir
    noise_levels: list[float] = list(cfg.noise.levels)

    # ── Load training history ─────────────────────────────────────────────
    history_path = os.path.join(results_dir, "training_history.json")
    if not os.path.exists(history_path):
        print(f"No training history found at {history_path}. Skipping loss/metric plots.")
        history = None
    else:
        with open(history_path) as f:
            history = json.load(f)

    # ── Load best model ───────────────────────────────────────────────────
    best_model_path = os.path.join(cfg.training.checkpoint_dir, cfg.training.best_model_name)
    if not os.path.exists(best_model_path):
        print(f"No trained model found at {best_model_path}. Skipping model-based plots.")
        model = None
    else:
        model = load_model(best_model_path, cfg, device)
        print(f"Loaded model from {best_model_path}")

    # ── Load validation data ──────────────────────────────────────────────
    if model is not None:
        _, val_loader, _ = build_dataloaders(
            data_dir=cfg.data.data_dir,
            image_size=cfg.data.image_size,
            val_split=cfg.data.val_split,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.data.num_workers,
        )

    # ── Generate plots ────────────────────────────────────────────────────
    if history is not None:
        plot_loss_curve(history, results_dir)
        plot_error_metrics(history, results_dir)

    if model is not None:
        plot_performance_matrix(model, val_loader, noise_levels, device, results_dir)
        generate_sample_outputs(
            model, val_loader, noise_levels, device, results_dir,
            num_samples=cfg.evaluation.num_sample_images,
        )

    print("\nEvaluation complete. All outputs saved to:", results_dir)
