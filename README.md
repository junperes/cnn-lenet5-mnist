# LeNet-5 CNN — Handwritten Digit Classification

Implementation of the LeNet-5 convolutional neural network architecture in PyTorch, trained on the MNIST dataset. Built during **NLW Operator (Edition 22)** by [Rocketseat](https://rocketseat.com.br).

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-red?logo=pytorch)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-99.06%25-brightgreen)

---

## About

LeNet-5 was proposed by Yann LeCun et al. in 1998 in *"Gradient-Based Learning Applied to Document Recognition"* and is one of the foundational architectures of modern deep learning. This project implements the original architecture with deliberate modern improvements, documents every decision, and covers the full ML workflow from raw data to a persisted, reloadable model.

## Architecture

| Layer | Type | Filters | Kernel | Output |
|-------|------|---------|--------|--------|
| C1 | Convolution | 6 | 5×5 | 28×28×6 |
| S2 | Max Pooling | — | 2×2 | 14×14×6 |
| C3 | Convolution | 16 | 5×5 | 10×10×16 |
| S4 | Max Pooling | — | 2×2 | 5×5×16 |
| C5 | Convolution | 120 | 5×5 | 1×1×120 |
| F6 | Fully Connected | — | — | 84 |
| Output | Fully Connected | — | — | 10 |

### Improvements over the original paper

| Component | Original (1998) | This implementation | Reason |
|-----------|----------------|---------------------|--------|
| Pooling | Average Pooling | **Max Pooling** | Preserves stronger features, better noise rejection |
| Activation | Tanh | **ReLU** | Avoids vanishing gradient, faster convergence |
| Input | 32×32 | **28×28 + padding=2** | Native MNIST resolution, no upscaling needed |

## Results

Trained for 10 epochs on 60,000 images, evaluated on 10,000 test images.

| Metric | Value |
|--------|-------|
| Overall accuracy | **99.06%** |
| Lowest per-digit | 97.72% (digit 9) |
| Highest per-digit | 99.82% (digit 1) |

## Notebook structure

The entire project lives in `lenet5.ipynb`, structured to run top-to-bottom:

1. Model definition with documented parameters
2. Architecture rationale and modification guide
3. Filter visualization before training
4. MNIST loading and exploration
5. Training loop with loss/accuracy history
6. Training curves
7. Test set evaluation — per-digit accuracy, confusion matrix, error examples
8. Filter visualization after training
9. Model persistence and reloading

## Setup

```bash
# Install dependencies
uv sync

# Launch notebook
uv run jupyter notebook lenet5.ipynb
```

Requires [uv](https://docs.astral.sh/uv/).
