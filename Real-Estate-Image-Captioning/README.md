# Real Estate Property Description Auto-Generation from Images

**Student:** Wania Shakeel
**Registration No.:** Mtech-DS26031
**Domain:** Deep Learning / Computer Vision / NLP
**Project Type:** Multimodal Deep Learning / Image Captioning

> **Dataset notice:** This project uses a **Synthetic/Demo Real Estate Image Dataset**, generated entirely inside the notebook. The images are simple schematic renderings (rectangles, a roof triangle, window/pool shapes), not photographs, and are never presented as real listings.

---

## Overview

A complete, self-contained **Jupyter Notebook** (`Real_Estate_Image_Captioning.ipynb`) that builds a multimodal image-captioning pipeline: given a property image, generate a natural-language description of its visible features (property type, bedroom count, amenities). No separate `.py` files — the notebook is the entire implementation, and it runs top to bottom without external downloads.

## Problem Statement

Real-estate platforms host large numbers of property images, and writing a description for each listing by hand takes real agent time. This project builds and evaluates a CNN + LSTM image-captioning model for this task, using a synthetic dataset specifically constructed so every training caption is strictly grounded in what's actually drawn in its paired image — removing any risk of the *training data* itself containing hallucinated features.

## Objectives

1. Prepare a property image-caption dataset (synthetic, generated in-notebook).
2. Preprocess property images for a CNN.
3. Extract visual features using a pretrained CNN (MobileNetV2).
4. Prepare captions with NLP preprocessing (tokenization, vocabulary, padding).
5. Build a multimodal captioning architecture (CNN features + LSTM decoder, fused by concatenation).
6. Train on a CPU-practical configuration.
7. Generate descriptions for unseen test images.
8. Evaluate with BLEU and ROUGE-L.
9. **Directly test whether the model is actually using the image at all** — not just assume it.
10. Discuss limitations, ethics, and future work based on real results.

## Dataset

- **150 synthetic property images** (`data/images/`), 30 each across 5 property types: Villa, Bungalow, Townhouse, Apartment, Studio.
- **`data/metadata.csv`**: `image_id, image_path, property_type, location, bedrooms, bathrooms, area, caption`.
- Every caption is generated from the **same structured attribute dictionary** used to render its image (bedroom count → window/bed count drawn; pool/garage/garden/balcony/modern kitchen → drawn only if the attribute is true). `location` is included as a metadata column but deliberately **not** mentioned in the caption text, since it's assigned independently of the image and couldn't genuinely be inferred from it.
- Split 80/10/10 (train/val/test = 120/15/15), stratified by property type, `random_state=42`.

## Technologies Used

Python, Jupyter, pandas, numpy, matplotlib, Pillow, scikit-learn, TensorFlow/Keras (MobileNetV2 CNN + Embedding/LSTM captioning model), nltk (BLEU). ROUGE-L is implemented directly in the notebook (LCS-based) to avoid an extra dependency. Designed to run on a CPU-only laptop — no GPU required.

## Project Structure

```
Real-Estate-Image-Captioning/
├── Real_Estate_Image_Captioning.ipynb   ← main, complete implementation
├── requirements.txt
├── README.md
├── data/
│   ├── metadata.csv
│   └── images/            (150 PNGs)
├── outputs/
│   ├── figures/            (10 PNG charts/diagrams)
│   ├── captions/generated_captions.csv
│   ├── models/             (trained model, tokenizer, config)
│   └── results/            (evaluation metrics, cached CNN features, run summary)
└── sample_outputs/         (sample_1.png … sample_6.png)
```

## Installation

```bash
pip install -r requirements.txt
```

## How to Run

```bash
jupyter notebook
```

Open `Real_Estate_Image_Captioning.ipynb` and run all cells top to bottom (`Kernel → Restart & Run All`). Already verified to execute end-to-end with zero errors. All paths are relative; all output directories are created automatically.

## Model Architecture

```
Property Image → MobileNetV2 (frozen) → L2-normalized feature vector ─┐
                                                                        ├→ Concatenate → Dense → Softmax → next word
Caption-so-far → Embedding → LSTM(256) ────────────────────────────────┘
```

A compact "merge" encoder–decoder captioning model. The CNN branch is frozen (transfer learning); only the embedding, LSTM, and fusion/output layers are trained, on caption-prefix examples exploded from each training caption.

## ⚠️ Most Important Finding — Please Read Before Reviewing Results

**This notebook doesn't just report BLEU/ROUGE-L — it directly tests whether the model is actually using the image at all, and reports what it found.**

The sandboxed environment used to build this notebook has **no internet access**, so MobileNetV2's pretrained ImageNet weights could not be downloaded (this is logged clearly wherever it happens; the notebook automatically falls back to an untrained network so it can still run end-to-end). A diagnostic in **Section 21b** checks generation diversity directly: it generates captions for a sample of training images and all test images, and counts how many distinct captions come out.

**Result of this run:** generation collapsed to essentially **one caption regardless of the input image**, on both training and test images (2 unique captions across 15 training images sampled, and 2 unique captions across all 15 test images) — even though teacher-forced validation next-word accuracy reached a reasonable-looking 76.5%. The notebook traces this (Section 28, Discussion) to the untrained CNN features being too weak, relative to the easily-learned language-model prior over this dataset's templated captions, for the model to actually key its word choices off the image.

**On a normal, internet-connected machine, pretrained ImageNet weights will download automatically**, and are expected to substantially reduce or resolve this collapse. **Anyone re-running this notebook should check Section 21b's output on their own run** to see whether real image-conditioned generation was achieved with real pretrained weights.

This is disclosed prominently because reporting only the aggregate BLEU/ROUGE-L numbers below, without this diagnostic, would have been misleading about what the model actually learned to do.

## Results (from this run, sandboxed / no internet access)

| Metric | Score |
|---|---:|
| BLEU (avg sentence-level) | 0.2879 |
| BLEU (corpus-level) | 0.3587 |
| ROUGE-L (avg F1) | 0.5649 |

**Read together with the finding above:** these non-zero scores are real, but — given the measured generation collapse — they largely reflect the single dominant generated caption sharing common words with many references, not genuine per-image understanding in this specific run.

## Evaluation Methodology

- **BLEU** (`nltk.translate.bleu_score`, smoothed): n-gram overlap with the reference caption.
- **ROUGE-L** (self-implemented, LCS-based F1): word-order-sensitive overlap without requiring exact n-gram matches.
- Both computed on the full 15-image held-out test split, saved to `outputs/results/evaluation_metrics.csv` and per-example to `outputs/captions/generated_captions.csv`.
- Automatic metrics measure textual overlap with one reference, not human-judged usefulness or accuracy — flagged explicitly in the notebook.

## Limitations

- Synthetic/demo dataset — will not transfer directly to real photographs.
- Small dataset (150 images) and small vocabulary (151 words), by design, for CPU practicality.
- **Generation-collapse risk without pretrained weights** — see the finding above; this is the most consequential limitation of this specific run.
- `bathrooms` and `area` are metadata fields not actually drawn in the images, so the model has no genuine visual basis for predicting them.
- Possible hallucination: even though training captions are grounded by construction, the model's own generated captions are not guaranteed to only mention visually-supported features — always requires human review before any real use.

## Ethical Considerations

Hallucinated property features in a real deployment could mislead buyers/renters or raise truth-in-advertising concerns; generated descriptions must always be reviewed by a human before publication, must never be presented as verified fact, and any real photo pipeline must consider privacy (people, personal belongings incidentally captured in photos). Full discussion in the notebook, Section 31.

## Future Work

Train on real (licensed) property photos; add attention or a Transformer decoder; try multimodal LLMs; multilingual generation; explicit object/room detection to ground claims more directly; mandatory human-in-the-loop review before publishing any generated text.
