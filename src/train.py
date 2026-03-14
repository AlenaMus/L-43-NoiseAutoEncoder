"""Training loop for the Progressive UNet denoising autoencoder.

Supports:
- Multi-level Gaussian noise training (random sigma per batch)
- Validation across all noise levels after each epoch
- Best-model checkpointing based on validation loss
- Early stopping on validation loss plateau
- Training history saved to JSON
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import Config
from .loss import DenoisingLoss
from .metrics import compute_psnr, compute_ssim, count_parameters
from .model import ProgressiveUNet, create_model
from .noise import GaussianNoiseAdder


# ── Early Stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training when validation loss stops improving.

    Args:
        patience: Number of epochs without improvement before stopping.
        min_delta: Minimum decrease in val loss to count as improvement.
    """

    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1

        return self.counter >= self.patience


# ── Validation ────────────────────────────────────────────────────────────────

def validate(
    model: ProgressiveUNet,
    val_loader: DataLoader,
    criterion: DenoisingLoss,
    noise_levels: list[float],
    device: torch.device,
) -> dict:
    """Run validation across all noise levels.

    Returns dict with keys: 'loss', 'psnr', 'ssim', and per-level entries
    like 'loss_0.1', 'psnr_0.1', etc.
    """
    model.eval()
    results: dict[str, float] = {}
    noise_adder = GaussianNoiseAdder(noise_levels=noise_levels)

    with torch.no_grad():
        for sigma in noise_levels:
            total_loss = 0.0
            total_psnr = 0.0
            total_ssim = 0.0
            n_batches = 0

            for images, _ in val_loader:
                images = images.to(device)
                batch_size = images.size(0)

                noisy, _ = noise_adder(images, sigma=sigma)
                sigma_tensor = torch.full((batch_size,), sigma, device=device)

                denoised = model(noisy, sigma_tensor)
                loss = criterion(denoised, images)

                total_loss += loss.item()
                total_psnr += compute_psnr(denoised, images)
                total_ssim += compute_ssim(denoised, images)
                n_batches += 1

            key = f"sigma_{sigma:.1f}"
            results[f"loss_{key}"] = total_loss / max(n_batches, 1)
            results[f"psnr_{key}"] = total_psnr / max(n_batches, 1)
            results[f"ssim_{key}"] = total_ssim / max(n_batches, 1)

    # Aggregate mean over all noise levels
    results["val_loss"] = sum(
        results[f"loss_sigma_{s:.1f}"] for s in noise_levels
    ) / len(noise_levels)
    results["val_psnr"] = sum(
        results[f"psnr_sigma_{s:.1f}"] for s in noise_levels
    ) / len(noise_levels)
    results["val_ssim"] = sum(
        results[f"ssim_sigma_{s:.1f}"] for s in noise_levels
    ) / len(noise_levels)

    return results


# ── Training Loop ─────────────────────────────────────────────────────────────

def train(cfg: Config, resume: bool = False) -> dict:
    """Run the full training pipeline.

    Args:
        cfg: Loaded Config object from config.yaml.

    Returns:
        training_history dict (also saved to training_results/training_history.json).
    """
    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    from .data_loader import build_dataloaders

    print("Loading dataset...")
    train_loader, val_loader, info = build_dataloaders(
        data_dir=cfg.data.data_dir,
        image_size=cfg.data.image_size,
        val_split=cfg.data.val_split,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.data.num_workers,
    )
    print(
        f"Dataset: {info['total']} images  "
        f"({info['cats']} cats, {info['dogs']} dogs)  "
        f"| train={info['train']}  val={info['val']}"
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = create_model(
        in_channels=cfg.model.in_channels,
        base_channels=cfg.model.base_channels,
        embed_dim=cfg.model.embed_dim,
        channel_mults=tuple(cfg.model.channel_mults),
    ).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    # ── Loss, Optimizer ──────────────────────────────────────────────────────
    criterion = DenoisingLoss(
        l1_weight=cfg.training.l1_weight,
        ssim_weight=cfg.training.ssim_weight,
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.training.epochs, eta_min=1e-6
    )

    # ── Noise ────────────────────────────────────────────────────────────────
    noise_levels: list[float] = list(cfg.noise.levels)
    noise_adder = GaussianNoiseAdder(
        noise_levels=noise_levels, clamp_output=cfg.noise.clamp_output
    )

    # ── Early Stopping ────────────────────────────────────────────────────────
    early_stopper: EarlyStopping | None = None
    if cfg.early_stopping.enabled:
        early_stopper = EarlyStopping(
            patience=cfg.early_stopping.patience,
            min_delta=cfg.early_stopping.min_delta,
        )

    # ── Checkpointing ─────────────────────────────────────────────────────────
    os.makedirs(cfg.training.checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(
        cfg.training.checkpoint_dir, cfg.training.best_model_name
    )
    last_model_path = os.path.join(
        cfg.training.checkpoint_dir, cfg.training.last_model_name
    )
    best_val_loss = float("inf")
    start_epoch = 1

    # ── Resume from last checkpoint ───────────────────────────────────────────
    if resume and os.path.exists(last_model_path):
        checkpoint = torch.load(last_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["val_loss"]
        print(f"Resumed from epoch {checkpoint['epoch']} (val_loss={best_val_loss:.4f})")
        # Advance scheduler to match resumed epoch
        for _ in range(checkpoint["epoch"]):
            scheduler.step()

    # ── History ───────────────────────────────────────────────────────────────
    history: dict = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
        "per_noise_level": {str(s): {"loss": [], "psnr": [], "ssim": []} for s in noise_levels},
        "epochs_completed": 0,
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "training_time_seconds": 0.0,
        "config": {
            "epochs": cfg.training.epochs,
            "batch_size": cfg.training.batch_size,
            "learning_rate": cfg.training.learning_rate,
            "noise_levels": noise_levels,
            "image_size": cfg.data.image_size,
        },
    }

    start_time = time.time()
    print(f"\nStarting training from epoch {start_epoch} to {cfg.training.epochs}...\n")

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{cfg.training.epochs}", leave=False)
        for images, _ in pbar:
            images = images.to(device)
            batch_size = images.size(0)

            # Randomly sample one noise level for this batch
            noisy, sigma = noise_adder(images)
            sigma_tensor = torch.full((batch_size,), sigma, device=device)

            optimizer.zero_grad()
            denoised = model(noisy, sigma_tensor)
            loss = criterion(denoised, images)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            n_train_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = train_loss_sum / max(n_train_batches, 1)

        # ── Validate ───────────────────────────────────────────────────────
        val_results = validate(model, val_loader, criterion, noise_levels, device)
        val_loss = val_results["val_loss"]
        val_psnr = val_results["val_psnr"]
        val_ssim = val_results["val_ssim"]

        # ── Log ────────────────────────────────────────────────────────────
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        for sigma in noise_levels:
            key = f"sigma_{sigma:.1f}"
            entry = history["per_noise_level"][str(sigma)]
            entry["loss"].append(val_results[f"loss_{key}"])
            entry["psnr"].append(val_results[f"psnr_{key}"])
            entry["ssim"].append(val_results[f"ssim_{key}"])

        print(
            f"Epoch {epoch:03d} | "
            f"train={train_loss:.4f} | "
            f"val={val_loss:.4f} | "
            f"PSNR={val_psnr:.2f}dB | "
            f"SSIM={val_ssim:.4f}"
        )

        # ── Save best model ────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best_epoch"] = epoch
            history["best_val_loss"] = best_val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": history["config"],
                },
                best_model_path,
            )
            print(f"  * Best model saved (val_loss={best_val_loss:.4f})")

        # ── Save last model ────────────────────────────────────────────────
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": history["config"],
            },
            last_model_path,
        )

        # ── Early stopping check ───────────────────────────────────────────
        if early_stopper is not None and early_stopper.step(val_loss, epoch):
            print(
                f"\nEarly stopping triggered at epoch {epoch}. "
                f"Best was epoch {early_stopper.best_epoch}."
            )
            break

        history["epochs_completed"] = epoch

    elapsed = time.time() - start_time
    history["training_time_seconds"] = elapsed
    history["epochs_completed"] = epoch

    # ── Save history ──────────────────────────────────────────────────────
    os.makedirs(cfg.evaluation.results_dir, exist_ok=True)
    history_path = os.path.join(cfg.evaluation.results_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(
        f"\nTraining complete in {elapsed / 60:.1f} min. "
        f"Best val loss: {best_val_loss:.4f} at epoch {history['best_epoch']}."
    )
    print(f"History saved to {history_path}")

    return history


def load_model(checkpoint_path: str, cfg: Config, device: torch.device) -> ProgressiveUNet:
    """Load a saved model checkpoint.

    Args:
        checkpoint_path: Path to .pth checkpoint file.
        cfg: Config used to build the model architecture.
        device: Target device.

    Returns:
        Model with loaded weights, set to eval mode.
    """
    model = create_model(
        in_channels=cfg.model.in_channels,
        base_channels=cfg.model.base_channels,
        embed_dim=cfg.model.embed_dim,
        channel_mults=tuple(cfg.model.channel_mults),
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
