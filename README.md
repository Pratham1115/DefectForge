# 🔩 DefectForge

> **AI-Powered Industrial Defect Detection & Synthetic Defect Generation**  
> Third-Year AIML Academic Project · November 2026

---

## Overview

DefectForge integrates two AI pipelines to solve a core industrial challenge — the scarcity of labelled defective product images for training quality inspection models:

| Module | Technology | Purpose |
|--------|-----------|---------|
| 🔍 **Defect Detection** | PatchCore + Anomalib | Identify and localise manufacturing defects |
| 🎨 **Synthetic Generation** | Stable Diffusion Inpainting + LoRA | Generate realistic defective product images |

---

## Project Structure

```
DefectForge/
├── app/                        # Streamlit dashboard
│   ├── main.py                 # Entry point
│   └── pages/
│       ├── home.py             # Home dashboard
│       ├── detection.py        # Defect detection UI
│       ├── generation.py       # Synthetic generation UI
│       ├── dataset.py          # Dataset management UI
│       └── evaluation.py       # Model evaluation UI
│
├── src/                        # Core Python library
│   ├── preprocessing/
│   │   └── image_processor.py  # OpenCV image pipeline
│   ├── detection/
│   │   └── patchcore_model.py  # PatchCore wrapper (Anomalib)
│   ├── generation/
│   │   └── synthetic_generator.py  # SD Inpainting + LoRA
│   ├── evaluation/
│   │   └── metrics.py          # Detection metrics + comparison
│   ├── dataset/
│   │   └── dataset_manager.py  # Dataset discovery & management
│   └── utils/
│       ├── logger.py           # Logging setup
│       └── config.py           # YAML config loader
│
├── data/
│   ├── raw/metal_nut/          # MVTec AD dataset (download separately)
│   └── synthetic/              # Generated images (pending/approved/rejected)
│
├── models/
│   ├── detection/patchcore/    # Trained PatchCore checkpoints
│   └── generation/lora_weights/ # LoRA fine-tuned weights
│
├── experiments/
│   └── configs/
│       ├── patchcore_baseline.yaml   # Experiment 1: Real data only
│       └── patchcore_augmented.yaml  # Experiment 2: Real + Synthetic
│
├── scripts/
│   ├── setup_dataset.py        # Verify dataset structure
│   ├── train_detector.py       # Train PatchCore model
│   ├── generate_defects.py     # Batch synthetic generation (CLI)
│   └── compare_experiments.py  # Print comparison report
│
├── notebooks/
│   └── defectforge_exploration.ipynb
│
├── tests/
│   └── unit/
│       ├── test_image_processor.py
│       └── test_metrics.py
│
├── outputs/                    # Saved heatmaps, evaluation results
├── logs/                       # Application logs
├── requirements.txt
├── requirements-minimal.txt
├── pyproject.toml
└── README.md
```

---

## Quick Start

### 1. Clone & Set Up Environment

```bash
git clone <your-repo-url>
cd DefectForge

# Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

> For GPU training, first install PyTorch with CUDA:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

---

### 2. Download Dataset

Download the **MVTec AD** dataset from:  
👉 https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Extract and place the `metal_nut` category under `data/raw/`:

```
data/raw/metal_nut/
├── train/good/          ← Normal training images
├── test/good/           ← Normal test images
├── test/bent/           ← Defective test images
├── test/color/
├── test/flip/
├── test/scratch/
└── ground_truth/        ← Pixel-level masks
```

Verify setup:
```bash
python scripts/setup_dataset.py --category metal_nut
```

---

### 3. Launch the Dashboard

```bash
streamlit run app/main.py
```

Open `http://localhost:8501` in your browser.

---

### 4. Train the Defect Detector

```bash
# Experiment 1 — Baseline (real images only)
python scripts/train_detector.py --config experiments/configs/patchcore_baseline.yaml

# Experiment 2 — Augmented (real + synthetic)
python scripts/train_detector.py --config experiments/configs/patchcore_augmented.yaml
```

---

### 5. Generate Synthetic Defects

**From the dashboard:** Navigate to 🎨 Synthetic Generation.

**From the CLI:**
```bash
python scripts/generate_defects.py \
  --defect_type scratch \
  --product "metal nut" \
  --severity moderate \
  --num_images 8 \
  --seed 42
```

---

### 6. Compare Experiments

```bash
python scripts/compare_experiments.py
```

---

## System Workflow

```
┌─────────────────────┐
│  Upload Product     │
│      Image          │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐     ┌──────────────────────┐
│  Image Preprocessing│     │  Text Prompt / Mask   │
│     (OpenCV)        │     │  (from user)          │
└────────┬────────────┘     └──────────┬───────────┘
         │                             │
         ▼                             ▼
┌─────────────────────┐     ┌──────────────────────┐
│  PatchCore Anomaly  │     │  Stable Diffusion    │
│  Detection          │     │  Inpainting + LoRA   │
└────────┬────────────┘     └──────────┬───────────┘
         │                             │
         ▼                             ▼
┌─────────────────────┐     ┌──────────────────────┐
│  Heatmap &          │     │  Generated Defect    │
│  Anomaly Score      │     │  Images (pending)    │
└────────┬────────────┘     └──────────┬───────────┘
         │                             │
         │                    Human Validation
         │                      (Approve/Reject)
         │                             │
         ▼                             ▼
┌──────────────────────────────────────────────────┐
│          Combined Training Dataset                │
│       (Real + Approved Synthetic Images)          │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
           ┌───────────────────────┐
           │  Model Re-training    │
           │  + Evaluation         │
           │  + Comparison Report  │
           └───────────────────────┘
```

---

## Technology Stack

| Technology | Version | Role |
|-----------|---------|------|
| Python | 3.10+ | Core language |
| PyTorch | ≥ 2.1 | Deep learning framework |
| Anomalib | ≥ 1.0 | PatchCore anomaly detection |
| OpenCV | ≥ 4.8 | Image preprocessing |
| Diffusers | ≥ 0.26 | Stable Diffusion pipeline |
| Transformers | ≥ 4.38 | HuggingFace backbone |
| Streamlit | ≥ 1.32 | Interactive dashboard |
| scikit-learn | ≥ 1.3 | Evaluation metrics |
| Plotly | ≥ 5.18 | Charts and visualisations |

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct classifications |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-Score | Harmonic mean of precision and recall |
| Image AUROC | Area under the ROC curve (image level) |
| Pixel AUROC | Area under the ROC curve (pixel level) |
| IoU | Intersection over Union (mask evaluation) |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Team Responsibilities

| Member | Area |
|--------|------|
| Member 1 | Dataset collection, preprocessing, annotation |
| Member 2 | PatchCore implementation, training, detection visualisation |
| Member 3 | Stable Diffusion setup, LoRA fine-tuning, synthetic generation |
| Member 4 | Streamlit dashboard, backend integration, evaluation visualisation |

---

## Dataset

**MVTec Anomaly Detection Dataset**  
📎 https://www.mvtec.com/research-teaching/datasets/mvtec-ad

> The dataset is **not included** in this repository. Download it separately and place it in `data/raw/`.

---

## Notes

- This is an **academic prototype** and not a certified industrial inspection system.
- Synthetic images must be validated by a human before being added to the training set.
- The original real test dataset is **never** mixed with synthetic data to ensure unbiased evaluation.
- LoRA fine-tuning requires a GPU with at least 10 GB VRAM or Google Colab with A100.

---

## License

Academic project — not licensed for commercial use.
