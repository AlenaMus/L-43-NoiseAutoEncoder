# Product Requirements Document (PRD)
# Progressive UNet Denoising Autoencoder

## 1. Executive Summary

This project implements an image denoising system using a Progressive UNet autoencoder architecture. The system trains on the Oxford IIIT Pet dataset (cats and dogs) to remove Gaussian noise at variable levels (0.1-1.0 scale). It includes a complete training pipeline, evaluation visualizations, and an interactive UI for custom image denoising.

## 2. Problem Statement

Digital images frequently suffer from noise introduced during acquisition, transmission, or compression. Manual noise removal is time-consuming and requires expertise. This project provides an automated deep learning solution that handles multiple noise intensities with a single model, enabling users to denoise images through an intuitive interface.

## 3. Goals & Success Metrics

### Primary Goals
- Train a single autoencoder model capable of denoising images across 4 noise levels
- Achieve visually meaningful noise reduction at all supported noise levels
- Provide an interactive UI for custom image denoising

### Success Metrics
| Metric | Target |
|--------|--------|
| MSE (noise level 0.1) | < 0.02 |
| MSE (noise level 0.3) | < 0.05 |
| MSE (noise level 0.6) | < 0.10 |
| MSE (noise level 1.0) | < 0.15 |
| Inference time | < 5 seconds per image |
| UI response time | < 3 seconds for upload/display |

## 4. User Personas

### Persona 1: ML Student
- Wants to understand autoencoder architectures through a practical project
- Needs clear training logs, visualizations, and well-documented code

### Persona 2: Image Processing Practitioner
- Wants to denoise custom images with configurable noise levels
- Needs an easy-to-use UI with real-time preview

### Persona 3: Researcher
- Wants to evaluate denoising performance across noise levels
- Needs comprehensive metrics and comparison visualizations

## 5. Use Cases

### UC-1: Train Denoising Model
**Actor**: User
**Flow**: Configure hyperparameters -> Run training -> Monitor loss curves -> Save best model
**Output**: Trained model checkpoint, training history, loss visualizations

### UC-2: Denoise Custom Image
**Actor**: User
**Flow**: Launch UI -> Upload image -> Set noise level -> Click denoise -> View results -> Save comparison
**Output**: Side-by-side comparison saved to custom_predictions_result/

### UC-3: Analyze Model Performance
**Actor**: User
**Flow**: Run evaluation -> View confusion matrix -> View loss/error curves -> View sample outputs
**Output**: All visualizations saved to training_results/

## 6. Functional Requirements

### FR-1: Data Management
| ID | Requirement | Priority |
|----|------------|----------|
| FR-1.1 | Copy Oxford IIIT Pet dataset from source path to local data/ directory | High |
| FR-1.2 | Load and preprocess images (resize, normalize to [0,1]) | High |
| FR-1.3 | Split dataset into 80% train / 20% validation | High |
| FR-1.4 | Use all 7,390 images (2,371 cats + 4,978 dogs, unbalanced) | High |
| FR-1.5 | Support configurable image dimensions (default 128x128 or 256x256) | Medium |

### FR-2: Noise Module
| ID | Requirement | Priority |
|----|------------|----------|
| FR-2.1 | Create dedicated noise module (src/noise.py) | High |
| FR-2.2 | Support Gaussian noise with configurable intensity (0.0-1.0 scale) | High |
| FR-2.3 | Ensure output pixel values remain clipped to [0,1] | High |
| FR-2.4 | Support reproducible noise generation with seed control | Medium |
| FR-2.5 | Provide noise visualization utility | Medium |

### FR-3: Model Architecture
| ID | Requirement | Priority |
|----|------------|----------|
| FR-3.1 | Implement UNet-style autoencoder with encoder-decoder paths | High |
| FR-3.2 | Include skip connections between encoder and decoder | High |
| FR-3.3 | Input: noisy image (B, 3, H, W), Output: denoised image (B, 3, H, W) | High |
| FR-3.4 | Output activation: sigmoid to ensure [0,1] range | High |
| FR-3.5 | Model size: 1-10M parameters | Medium |

### FR-4: Training Pipeline
| ID | Requirement | Priority |
|----|------------|----------|
| FR-4.1 | Train with MSE loss function | High |
| FR-4.2 | Use Adam optimizer with configurable learning rate | High |
| FR-4.3 | Train on 4 noise levels: [0.1, 0.3, 0.6, 1.0] | High |
| FR-4.4 | Randomly sample noise levels during training | High |
| FR-4.5 | Validate on all 4 noise levels separately | High |
| FR-4.6 | Save model checkpoints (best validation loss) | High |
| FR-4.7 | Log training history to JSON | Medium |
| FR-4.8 | Support early stopping | Low |

### FR-5: Evaluation & Visualization
| ID | Requirement | Priority |
|----|------------|----------|
| FR-5.1 | Generate and save loss curve plot (training_results/loss_curve.png) | High |
| FR-5.2 | Generate and save error metrics visualization (training_results/error_metrics.png) | High |
| FR-5.3 | Generate and save confusion/performance matrix (training_results/confusion_matrix.png) | High |
| FR-5.4 | Generate sample denoised outputs at each noise level | High |

### FR-6: User Interface
| ID | Requirement | Priority |
|----|------------|----------|
| FR-6.1 | Upload custom image (JPEG, PNG, BMP) | High |
| FR-6.2 | Noise level slider (0.0 to 1.0 scale) | High |
| FR-6.3 | Denoise button to trigger model inference | High |
| FR-6.4 | Display original, noisy, and denoised images side-by-side | High |
| FR-6.5 | Save comparison screenshot to custom_predictions_result/ | High |
| FR-6.6 | Error handling with user-friendly messages | Medium |

## 7. Non-Functional Requirements

| ID | Requirement | Target |
|----|------------|--------|
| NFR-1 | Model inference time | < 5 seconds on CPU |
| NFR-2 | UI responsiveness | < 3 seconds for image upload/display |
| NFR-3 | Python version compatibility | 3.8+ |
| NFR-4 | GPU support | Optional (CUDA if available) |
| NFR-5 | Cross-platform | Windows (primary), Linux compatible |

## 8. Technical Specifications

### Tech Stack
- **Language**: Python 3.8+
- **Deep Learning**: PyTorch
- **Image Processing**: Pillow, OpenCV (optional)
- **Visualization**: Matplotlib, seaborn
- **UI Framework**: Gradio (recommended) or Streamlit
- **Data**: NumPy, torchvision

### Project Directory Structure
```
L-43-ProgressiveUnetArchitectures/
├── PRD.md
├── ARCHITECTURE.md
├── tasks.json
├── requirements.txt
├── config.yaml
├── main.py
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration loader
│   ├── data_loader.py     # Dataset and DataLoader
│   ├── noise.py           # Noise addition module
│   ├── model.py           # UNet autoencoder architecture
│   ├── train.py           # Training loop
│   ├── evaluate.py        # Evaluation and visualization
│   └── ui.py              # User interface
├── data/
│   └── oxford-iiit-pet/   # Copied dataset
├── models/
│   └── best_model.pth     # Trained model checkpoint
├── training_results/
│   ├── loss_curve.png
│   ├── error_metrics.png
│   ├── confusion_matrix.png
│   └── training_history.json
└── custom_predictions_result/
    └── (saved comparison screenshots)
```

## 9. Scope

### In Scope
- Gaussian noise addition and removal
- UNet autoencoder architecture
- Training on Oxford IIIT Pet dataset (cats & dogs)
- 4 noise level training
- Interactive UI for custom image denoising
- Training visualizations (loss, error, confusion matrix)
- Save results functionality

### Out of Scope
- Other noise types (salt & pepper, Poisson, speckle)
- Video denoising
- Real-time camera denoising
- Mobile deployment
- Multi-GPU distributed training
- Image super-resolution

## 10. Risk Assessment

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| Model doesn't converge | High | Low | Use proven UNet architecture, tune LR |
| High noise levels produce poor results | Medium | Medium | Progressive training, noise-conditioned model |
| Dataset too small for generalization | Medium | Low | Data augmentation (flips, rotations) |
| GPU memory insufficient | Medium | Medium | Reduce batch size, image size |
| UI framework compatibility issues | Low | Low | Use Gradio (simple, well-tested) |
| Long training time | Medium | Medium | Early stopping, checkpoint resumption |

## 11. Timeline

| Week | Milestone | Tasks |
|------|-----------|-------|
| 1 | Setup & Data Pipeline | Project setup, dataset, noise module, model architecture |
| 2 | Training & Evaluation | Training loop, multi-level training, visualizations |
| 3 | UI Development | Image upload, slider, inference, save results |
| 4 | Polish & Documentation | Testing, documentation, cleanup |

**Total estimated effort**: ~72 hours
