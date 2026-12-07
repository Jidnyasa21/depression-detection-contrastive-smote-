# depression-detection-contrastive-smote
Two-stage speech and text pipeline with supervised contrastive learning and latent-space SMOTE for depression screening.

# Supervised Contrastive Fusion and Latent-Space Oversampling for Depression Detection

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue?style=for-the-badge)

A lightweight two-stage method for depression screening from interview recordings. Pretrained speech and language embeddings are fused in a latent space shaped by a supervised contrastive loss, and the minority class is oversampled inside that space before a linear classifier makes the decision.

> **Research prototype, not a diagnostic tool.**

---

## Overview

Pretrained speech and language models produce embeddings in which patients and controls overlap heavily. Clinical datasets are also often imbalanced. This project addresses both problems:

1. **Stage 1: Contrastive fusion.** Acoustic embeddings from XLSR-53 and linguistic embeddings from a multilingual sentence encoder (applied to Whisper transcripts) are fused into a 256-dimensional latent space. The encoder is trained with cross-entropy plus a supervised contrastive loss.
2. **Stage 2: Latent-space oversampling.** The encoder is frozen, the minority class is oversampled with SMOTE in the learned latent space, and a logistic-regression classifier is fitted on the balanced set.

![Pipeline overview](assets/pipeline.png)
*Figure 1: Overview of the two-stage pipeline.*

---

## Results

Evaluation uses speaker-grouped stratified 5-fold cross-validation on the Androids Corpus (116 speakers). Metrics are speaker-level macro-F1. Only the training folds are under-sampled, while test folds stay unchanged.

| Method | 1:2 | 1:4 | 1:8 |
|---|---|---|---|
| MLP (cross-entropy), no correction | 0.684 | 0.598 | 0.472 |
| MLP (cross-entropy) + class weights | 0.712 | 0.654 | 0.581 |
| **Contrastive + latent SMOTE (proposed)** | **0.785** | **0.742** | **0.704** |

![Robustness to imbalance](assets/robustness_plot.png)
*Figure 2: Speaker-level macro-F1 as patients are under-sampled.*

![Embedding space](assets/umap_projection.png)
*Figure 3: UMAP projections of held-out windows. Raw embeddings (left), cross-entropy only (middle), and contrastive (right). Red: patients; blue: controls. UMAP is a qualitative visualisation.*

---

## Key Design Decisions

- **Speaker-grouped splits.** All windows from one speaker stay in one fold, which prevents the model from memorising speakers.
- **Oversampling after contrastive training.** The encoder is frozen first, so synthetic points cannot distort the representation.
- **No test-time tuning.** The threshold (0.5), temperature (0.1), and loss weight (0.5) were fixed in advance.

---

## Limitations

- Evidence comes from a single small corpus recorded at one site.
- Recording-condition shortcuts cannot be ruled out.
- Results are from a single speaker-grouped split. The 1:8 setting retains only about five patient speakers in training, so absolute values carry considerable variance.
- The system has not been tested in clinical settings.

---

## Dataset

This project uses the **Androids Corpus**, which is publicly available for academic, non-commercial use: https://github.com/androidscorpus/data. The data is not redistributed in this repository.

---

## Paper

📄 [Read the full paper](paper/depression_detection_contrastive_smote.pdf)

**Citation**
```bibtex
@article{bhosale2026depression,
  title   = {Supervised Contrastive Fusion and Latent-Space Oversampling of Pretrained Speech and Text Embeddings for Depression Detection},
  author  = {Bhosale, Jidnyasa},
  journal = {Manuscript in preparation},
  year    = {2026}
}
```

---

## Tech Stack

PyTorch · Hugging Face Transformers · Sentence-Transformers · faster-whisper · scikit-learn · imbalanced-learn · UMAP · Google Colab

---

## Author

**Jidnyasa Bhosale**
Department of Artificial Intelligence, National Institute of Technology Surat

[GitHub](https://github.com/Jidnyasa21) · [LinkedIn](https://linkedin.com/in/jidnyasa-bhosale/) · bhosalejidnyasa@gmail.com
