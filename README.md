# 😊 Facial Emotion Recognition — MLP with PyTorch

A deep learning pipeline for recognising 5 facial emotions from grayscale face images, built with a custom Multi-Layer Perceptron in PyTorch.

---

## ✨ Features

- ✅ **EDA** — class distribution chart before modelling
- ✅ **Data augmentation** — random flip, rotation, colour jitter (train only)
- ✅ **MLP** — 5-block funnel architecture with BatchNorm, GELU, and Dropout
- ✅ **Kaiming initialisation** for better gradient flow from the start
- ✅ **AdamW + Cosine Annealing** — better generalisation than Adam + StepLR
- ✅ **Label smoothing** — prevents overconfidence
- ✅ **Gradient clipping** — prevents exploding gradients
- ✅ **Early stopping** — saves best checkpoint automatically
- ✅ **Training curves** with best-val marker
- ✅ **Dual confusion matrix** — raw counts + row-normalised
- ✅ **Per-class accuracy bar chart**
- ✅ **Single-image inference demo** with confidence scores

---

## 🏷️ Classes

| Label | Emotion |
|-------|---------|
| 0 | Angry |
| 1 | Fear |
| 2 | Happy |
| 3 | Sad |
| 4 | Surprise |

---

## 🧠 Architecture

```
Input: 48×48 grayscale image → Flatten → 2304 features

Block 1: Linear(2304→1024) → BN → GELU → Dropout(0.3)
Block 2: Linear(1024→512)  → BN → GELU → Dropout(0.2)
Block 3: Linear(512→256)   → BN → GELU → Dropout(0.1)
Block 4: Linear(256→64)    → BN → GELU → Dropout(0.05)
Output: Linear(64→5)
```

**Why these choices?**
- `BatchNorm1d` — stabilises activations across the batch, allows higher LR
- `GELU` — smoother than ReLU, better gradient flow through deep layers
- Decreasing Dropout — earlier layers learn general features and need more regularisation
- `label_smoothing=0.1` — softens targets, prevents overconfident predictions

---

## ⚙️ Training Config

| Setting | Value |
|---------|-------|
| Optimiser | AdamW (lr=1e-3, wd=1e-4) |
| Scheduler | CosineAnnealingLR (T_max=100) |
| Loss | CrossEntropy + label_smoothing=0.1 |
| Batch size | 64 |
| Max epochs | 100 |
| Early stopping patience | 10 |
| Gradient clip | max_norm=1.0 |
| Image size | 48×48 grayscale |
| Train/Val split | 85% / 15% |

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/atdorry/emotion-recognition-mlp.git
cd emotion-recognition-mlp
pip install -r requirements.txt
```

### 2. Set up Kaggle credentials

```bash
# Place kaggle.json in ~/.kaggle/
# Or set environment variables:
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
```

### 3. Run the notebook

```bash
jupyter notebook Emotion_Recognition_MLP.ipynb
```

---

## 📦 Requirements

```
torch
torchvision
matplotlib
seaborn
numpy
scikit-learn
kagglehub
jupyter
```

---

## 📄 License

MIT License

---

## 👤 Author

**Abdelrahman Tamer Dorry**
AI Engineering Student — Galala University
[LinkedIn](https://www.linkedin.com/in/abdelrahman-dorry) · [GitHub](https://github.com/atdorry)
