# L43 — CNN Denoising Autoencoder with Noise Creator

This exercise builds an end-to-end image denoising pipeline using a **Convolutional Autoencoder** trained on real face photographs. The model learns to reconstruct clean images from artificially noised versions of them.

---

## Overview

The full pipeline runs in six stages:

1. **Download** clean images from Google Cloud Storage (2,315 male face photos)
2. **Generate noise** — add Gaussian noise at a user-chosen level (0–100)
3. **Preprocess** — resize all images to 64×64, normalize to [0,1], split 80/20 train/test
4. **Build** a CNN Denoising Autoencoder in TensorFlow/Keras
5. **Train** for 50 epochs using MSE loss against the clean targets
6. **Evaluate** by plotting the loss curve and comparing Clean | Noisy | Reconstructed samples

---

## Dataset

- **Source:** Google Cloud Storage bucket `ai-dev-course`, folder `MalesPICS/`
- **Size:** 2,315 RGB face images
- **Split:** 1,852 training / 463 validation (80/20, shuffled with seed 42)
- **Target resolution:** 64×64 pixels

---

## Noise Creator

The noise is added using a **Gaussian noise function** where the standard deviation (`sigma`) scales linearly with the chosen level:

```
sigma = (level / 100.0) × 255.0
```

A level of `0` produces no noise; `100` produces maximum noise (sigma = 255). In this run, **noise level 20** was used — equivalent to sigma ≈ 51 pixel units on the 0–255 scale.

---

## Model Architecture

The model is a symmetric **encoder–decoder** (autoencoder). The encoder compresses the image down to a compact latent representation; the decoder reconstructs the clean image from it.

![Model Definition](Model%20Definition.jpg)

| Stage | Layer | Output Shape |
|---|---|---|
| Input | — | 64×64×3 |
| Encoder | Conv2D(32) + MaxPool | 32×32×32 |
| Encoder | Conv2D(64) + MaxPool | 16×16×64 |
| Encoder | Conv2D(128) + MaxPool | **8×8×128** (latent) |
| Decoder | Conv2D(128) + UpSample | 16×16×128 |
| Decoder | Conv2D(64) + UpSample | 32×32×64 |
| Decoder | Conv2D(32) + UpSample | 64×64×32 |
| Output | Conv2D(3, sigmoid) | **64×64×3** |

**Total parameters:** 333,955 (~1.27 MB)

- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE) vs. the clean image
- **Metric:** Mean Absolute Error (MAE)

---

## Training

- **Epochs:** 50
- **Batch size:** 32
- **Starting train loss (epoch 1):** 0.0379
- **Final train loss (epoch 50):** 0.0034
- **Final val loss (epoch 50):** 0.0039

The model converged quickly — the sharpest drop occurred in the first ~5 epochs, with gradual improvement continuing through epoch 50. Train and validation curves track closely together, indicating no significant overfitting.

### Training vs Validation Loss

![Training vs Validation Loss](Training%20vs%20Validation%20Loss.jpg)

---

## Results

After training, the model was tested on held-out images. Each row below shows the same face in three states: the original clean photo, the noisy version fed into the model, and the model's reconstructed output.

![Clean | Noisy | Reconstructed](Clean-Noisy-Reconstructed.jpg)

The autoencoder successfully removes the Gaussian noise, recovering the main facial features. The reconstructed images are slightly softer than the originals — a typical characteristic of MSE-trained autoencoders — but the key structures (face shape, eyes, hair) are clearly preserved.

---

## Tech Stack

| Library | Purpose |
|---|---|
| TensorFlow / Keras | Model definition and training |
| NumPy | Array operations and noise generation |
| Pillow (PIL) | Image loading, resizing, saving |
| Matplotlib | Loss curve and result visualization |
| google-cloud-storage | Downloading images from GCS |

---

## How to Run

1. Open `denoising_autoencoder.ipynb` in Google Colab.
2. Authenticate to Google Cloud when prompted.
3. Enter a noise level between `0` and `100` when prompted (e.g., `20`).
4. Run all cells. Training takes approximately 1–2 minutes on a Colab GPU.
