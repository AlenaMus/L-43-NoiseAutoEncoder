"""Main entry point for the Progressive UNet Denoising Autoencoder project.

Usage:
    python main.py --setup-data          # Copy Oxford IIIT Pet dataset
    python main.py --train               # Train the model
    python main.py --evaluate            # Generate evaluation visualisations
    python main.py --ui                  # Launch interactive Gradio UI
    python main.py --test-model          # Smoke-test model forward pass
    python main.py --config path/to/config.yaml  # Use custom config (combine with any flag)
"""

import argparse
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Progressive UNet Denoising Autoencoder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: auto-detect in current directory)",
    )
    parser.add_argument("--setup-data", action="store_true", help="Copy dataset from source path")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation and save plots")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio UI")
    parser.add_argument("--test-model", action="store_true", help="Test model forward pass")
    return parser.parse_args()


def cmd_setup_data(cfg) -> None:
    from src.data_loader import copy_dataset
    copy_dataset(cfg.data.source_path, cfg.data.data_dir)


def cmd_train(cfg) -> None:
    from src.train import train
    train(cfg)


def cmd_evaluate(cfg) -> None:
    from src.evaluate import evaluate
    evaluate(cfg)


def cmd_ui(cfg) -> None:
    from src.ui import launch_ui
    launch_ui(cfg)


def cmd_test_model(cfg) -> None:
    """Quick smoke-test: build model, run a forward pass, print parameter count."""
    import torch
    from src.model import create_model
    from src.metrics import count_parameters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = create_model(
        in_channels=cfg.model.in_channels,
        base_channels=cfg.model.base_channels,
        embed_dim=cfg.model.embed_dim,
        channel_mults=tuple(cfg.model.channel_mults),
    ).to(device)

    params = count_parameters(model)
    print(f"Parameters: {params:,}  (~{params * 4 / 1e6:.1f} MB float32)")

    # Dummy forward pass
    batch = 2
    size = cfg.data.image_size
    x = torch.rand(batch, 3, size, size, device=device)
    sigma = torch.tensor([0.1, 0.5], device=device)

    output = model(x, sigma)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} != {x.shape}"
    print(f"Forward pass OK  input {tuple(x.shape)} -> output {tuple(output.shape)}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}] (expected [0, 1])")


def main() -> None:
    args = parse_args()

    # Load config
    from src.config import load_config
    cfg = load_config(args.config)

    # Dispatch
    if not any([args.setup_data, args.train, args.evaluate, args.ui, args.test_model]):
        print("No action specified. Use --help to see available options.")
        sys.exit(0)

    if args.setup_data:
        cmd_setup_data(cfg)

    if args.test_model:
        cmd_test_model(cfg)

    if args.train:
        from src.train import train
        train(cfg, resume=args.resume)

    if args.evaluate:
        cmd_evaluate(cfg)

    if args.ui:
        cmd_ui(cfg)


if __name__ == "__main__":
    main()
