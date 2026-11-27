# RSAI Assignment 3: Backdoors, Poisoning, and Repair

This assignment runs a BadNets-style backdoor attack on a ResNet-18 trained on CIFAR-10. It then finds the poisoned samples with **Activation Clustering** and repairs the model by retraining it on the filtered data.

Everything is in a single notebook: [`RSAI_Assignment_3_Solution.ipynb`](RSAI_Assignment_3_Solution.ipynb).

## Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 (45k train / 5k balanced val / 10k test) |
| Model | ResNet-18 with a 3×3 stem conv and no max-pool (adapted for 32×32 inputs) |
| Target class | 0 (airplane) |
| Trigger | 5×5 white square in the bottom-right corner |
| Poison rate | 5% of non-target training images (2,025 images), relabelled as airplane |
| Training | SGD (lr 0.1, momentum 0.9, wd 5e-4), cosine LR, 30 epochs, batch 128 |
| Seed | 42 |

## Pipeline

1. **Part 1A: Attack.** Train a clean baseline and a poisoned model. Report clean test accuracy and Attack Success Rate (ASR), which is the fraction of triggered non-airplane test images classified as airplane.
2. **Part 1B: Detection.** Take the penultimate-layer (avgpool, 512-d) activations of every training sample labelled airplane. Then run StandardScaler → FastICA (15 components) → KMeans (k=2, 20 inits) and flag the **smaller cluster** as poisoned.
3. **Part 1C: Repair.** Remove the flagged samples and retrain from scratch with the same architecture and schedule.
4. **Part 2: Theory.** Written answers on why clean accuracy is not enough, and why to cluster hidden representations instead of raw pixels.

## Results

These numbers come from the full run in commit `f51a4d5`.

| Model | Clean Test Acc | ASR |
|---|---|---|
| Clean baseline | 92.50% | 0.84% |
| Poisoned | 92.79% | **98.44%** |
| Repaired | 92.94% | 0.94% |

**Detection** (6,525 airplane-labelled samples, 2,025 of them poisoned):

| Precision | Recall | F1 |
|---|---|---|
| 1.000 | 0.996 | 0.998 |

The defence flagged 2,017 samples and retrained on the remaining 42,983. The backdoor is gone after repair and clean accuracy did not drop.

### Figures

| Attack summary | Repair summary |
|---|---|
| ![Attack summary](attack_summary.png) | ![Repair summary](repair_summary.png) |

**Activation clustering** (2-D PCA of the ICA features):

![Clustering](clustering_visualization.png)

**Sample images from each cluster:**

![Cluster samples](cluster_samples.png)

## Running

Requirements: Python 3.10+, PyTorch, torchvision, scikit-learn, matplotlib and numpy. A GPU is strongly recommended because the notebook trains three ResNet-18 models for 30 epochs each.

```bash
pip install torch torchvision scikit-learn matplotlib numpy jupyter
jupyter notebook RSAI_Assignment_3_Solution.ipynb
```

CIFAR-10 is downloaded to `./data/` on the first run. The notebook also writes these outputs:

- `attack_summary.png`, `clustering_visualization.png`, `cluster_samples.png`, `repair_summary.png`
- `sample_poisoned_images/`: 100 poisoned training images plus a contact sheet
- `suspicious_images/`: every sample the defence flagged, plus a contact sheet

## Repository layout

```
.
├── RSAI_Assignment_3_Solution.ipynb   # full solution (code + Part 2 answers)
├── attack_summary.png
├── clustering_visualization.png
├── cluster_samples.png
├── repair_summary.png
└── README.md
```
