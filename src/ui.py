"""Gradio interactive UI for custom image denoising.

Workflow:
  1. User uploads an image (JPEG, PNG, BMP)
  2. User selects a noise level via slider (0.0 – 1.0)
  3. Clicks "Denoise" → model applies noise + denoises
  4. Three images displayed side-by-side: original / noisy / denoised
  5. Optional: save the comparison grid to custom_predictions_result/
"""

import os
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

from .config import Config
from .model import ProgressiveUNet
from .noise import GaussianNoiseAdder


# ── Image helpers ─────────────────────────────────────────────────────────────

def _to_tensor(pil_img: Image.Image, size: int) -> torch.Tensor:
    """PIL → float32 tensor (3, size, size) in [0, 1]."""
    from torchvision import transforms
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    return tf(pil_img.convert("RGB"))


def _to_pil(tensor: torch.Tensor) -> Image.Image:
    """(3, H, W) float tensor in [0,1] → PIL image."""
    arr = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def _make_comparison_grid(
    original: Image.Image,
    noisy: Image.Image,
    denoised: Image.Image,
    sigma: float,
) -> Image.Image:
    """Stitch three images side by side with labels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ["Original", f"Noisy (σ={sigma:.2f})", "Denoised"]
    imgs = [original, noisy, denoised]
    for ax, title, img in zip(axes, titles, imgs):
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.tight_layout()

    # Render to PIL
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).copy()


# ── Inference ─────────────────────────────────────────────────────────────────

def _denoise_image(
    model: ProgressiveUNet,
    pil_img: Image.Image,
    sigma: float,
    image_size: int,
    device: torch.device,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Run denoising inference on a PIL image.

    Returns:
        Tuple of (original_pil, noisy_pil, denoised_pil) — all at model resolution.
    """
    noise_adder = GaussianNoiseAdder(clamp_output=True)
    img_tensor = _to_tensor(pil_img, image_size).to(device)  # (3, H, W)

    with torch.no_grad():
        noisy_tensor, _ = noise_adder(img_tensor, sigma=sigma)
        sigma_tensor = torch.tensor([sigma], device=device)
        denoised_tensor = model(noisy_tensor.unsqueeze(0), sigma_tensor).squeeze(0)

    return _to_pil(img_tensor), _to_pil(noisy_tensor), _to_pil(denoised_tensor)


# ── Gradio app ────────────────────────────────────────────────────────────────

def build_ui(cfg: Config) -> gr.Blocks:
    """Build and return the Gradio Blocks application.

    The model is loaded once at startup and reused for all inference calls.
    """
    from .train import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions_dir = cfg.ui.predictions_dir
    image_size: int = cfg.data.image_size
    best_model_path = os.path.join(cfg.training.checkpoint_dir, cfg.training.best_model_name)

    # ── Load model ────────────────────────────────────────────────────────
    model_state: dict = {"model": None, "error": None}

    if not os.path.exists(best_model_path):
        model_state["error"] = (
            f"Trained model not found at '{best_model_path}'.\n"
            "Please run training first:  python main.py --train"
        )
    else:
        try:
            model_state["model"] = load_model(best_model_path, cfg, device)
            print(f"UI: model loaded from {best_model_path} on {device}")
        except Exception as exc:
            model_state["error"] = f"Failed to load model: {exc}"

    # ── Inference callback ────────────────────────────────────────────────
    def denoise(
        uploaded_image: np.ndarray | None,
        sigma: float,
    ) -> tuple:
        if model_state["error"]:
            msg = model_state["error"]
            return None, None, None, msg

        if uploaded_image is None:
            return None, None, None, "Please upload an image first."

        model: ProgressiveUNet = model_state["model"]

        try:
            pil_img = Image.fromarray(uploaded_image.astype(np.uint8))
            orig, noisy, denoised = _denoise_image(model, pil_img, sigma, image_size, device)
            status = f"Done — σ={sigma:.2f} | image size: {orig.size[0]}×{orig.size[1]}"
            return (
                np.array(orig),
                np.array(noisy),
                np.array(denoised),
                status,
            )
        except Exception as exc:
            return None, None, None, f"Error during denoising: {exc}"

    # ── Save callback ─────────────────────────────────────────────────────
    def save_result(
        original_arr: np.ndarray | None,
        noisy_arr: np.ndarray | None,
        denoised_arr: np.ndarray | None,
        sigma: float,
    ) -> str:
        if any(arr is None for arr in [original_arr, noisy_arr, denoised_arr]):
            return "Nothing to save — run denoising first."

        try:
            os.makedirs(predictions_dir, exist_ok=True)
            orig = Image.fromarray(original_arr.astype(np.uint8))
            noisy = Image.fromarray(noisy_arr.astype(np.uint8))
            denoised = Image.fromarray(denoised_arr.astype(np.uint8))

            grid = _make_comparison_grid(orig, noisy, denoised, sigma)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"denoised_{timestamp}_sigma{sigma:.2f}.png".replace(".", "p", 1)
            path = os.path.join(predictions_dir, fname)
            grid.save(path)
            return f"Saved to {path}"
        except Exception as exc:
            return f"Save failed: {exc}"

    # ── Layout ────────────────────────────────────────────────────────────
    with gr.Blocks(title="Progressive UNet Image Denoiser") as demo:
        gr.Markdown("# Progressive UNet — Image Denoiser")
        if model_state["error"]:
            gr.Markdown(f"> **Warning:** {model_state['error']}")

        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.Image(label="Upload Image", type="numpy")
                slider = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.05, value=0.3,
                    label="Noise Level (σ)",
                )
                denoise_btn = gr.Button("Denoise", variant="primary")
                status_box = gr.Textbox(label="Status", interactive=False)
                save_btn = gr.Button("Save Comparison")
                save_status = gr.Textbox(label="Save Status", interactive=False)

            with gr.Column(scale=3):
                with gr.Row():
                    out_orig = gr.Image(label="Original", type="numpy")
                    out_noisy = gr.Image(label="Noisy", type="numpy")
                    out_denoised = gr.Image(label="Denoised", type="numpy")

        # State to pass images between denoise and save
        state_orig = gr.State(None)
        state_noisy = gr.State(None)
        state_denoised = gr.State(None)
        state_sigma = gr.State(0.3)

        def _denoise_and_store(img, sig):
            o, n, d, status = denoise(img, sig)
            # Auto-save after every successful denoising
            save_msg = ""
            if o is not None:
                save_msg = save_result(o, n, d, sig)
                status = f"{status} | {save_msg}"
            return o, n, d, status, o, n, d, sig

        denoise_btn.click(
            fn=_denoise_and_store,
            inputs=[upload, slider],
            outputs=[out_orig, out_noisy, out_denoised, status_box,
                     state_orig, state_noisy, state_denoised, state_sigma],
        )

        save_btn.click(
            fn=save_result,
            inputs=[state_orig, state_noisy, state_denoised, state_sigma],
            outputs=[save_status],
        )

    return demo


def launch_ui(cfg: Config) -> None:
    """Build and launch the Gradio UI."""
    demo = build_ui(cfg)
    demo.launch(
        server_port=8090,
        share=cfg.ui.share,
    )
