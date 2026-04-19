# Satellite Land Cover Segmentation using Deep Learning

Multi-class land cover classification on satellite imagery using **U-Net** with a pretrained ResNet34 encoder, trained on the **EuroSAT** dataset (Sentinel-2 satellite imagery).

Classifies satellite image patches into 10 land cover types: Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, Pasture, Permanent Crop, Residential, River, and Sea/Lake.

---

## Motivation

Accurate land cover mapping from satellite imagery is critical for urban planning, agriculture monitoring, disaster response, and environmental governance. This project bridges traditional remote sensing workflows (Google Earth Engine, QGIS) with modern deep learning — applying computer vision to real geospatial data.

Directly extends prior work on land price prediction and soil organic carbon estimation via satellite imagery, adding pixel-level semantic understanding through deep learning.

---

## Results

| Model | Val Accuracy | Test Accuracy |
|:------|:------------:|:-------------:|
| U-Net (ResNet34, pretrained) | 97.7% | 97.38% |

### Per-Class Accuracy

| Land Cover Class | Correct | Total | Accuracy |
|:-----------------|:-------:|:-----:|:--------:|
| AnnualCrop | 288 | 300 | 96.0% |
| Forest | 292 | 297 | 98.3% |
| HerbaceousVegetation | 292 | 302 | 96.7% |
| Highway | 265 | 269 | 98.5% |
| Industrial | 248 | 257 | 96.5% |
| Pasture | 179 | 187 | 95.7% |
| PermanentCrop | 243 | 254 | 95.7% |
| Residential | 309 | 314 | 98.4% |
| River | 238 | 245 | 97.1% |
| SeaLake | 274 | 275 | 99.6% |
| **Overall** | **2628** | **2700** | **97.38%** |

**Key finding:** U-Net with a pretrained ResNet34 encoder achieves 97.38% test accuracy across all 10 land cover classes, with every class exceeding 95% accuracy. SeaLake reached 99.6% accuracy while the most challenging class (Pasture) still achieved 95.7% — demonstrating the effectiveness of transfer learning from ImageNet to satellite imagery classification.

**Sample predictions:**

Satellite patches from EuroSAT across diverse land cover types — Forest, Residential, River, Highway — correctly classified by the model after training.

---

## Project Structure

```
satellite-land-cover-segmentation/
├── src/
│   ├── download_data.py   # Download EuroSAT dataset automatically
│   ├── dataset.py         # EuroSAT PyTorch Dataset + DataLoaders
│   ├── model.py           # U-Net (pretrained ResNet34 + from-scratch variant)
│   ├── train.py           # Training loop, checkpointing, curves
│   └── evaluate.py        # Confusion matrix, per-class accuracy, sample grid
├── data/                  # EuroSAT dataset (gitignored)
├── results/               # Output plots and metrics (gitignored)
│   └── models/            # Saved checkpoints (gitignored)
├── assets/                # README images
├── requirements.txt
└── README.md
```

---

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/sanveer-singh-suneja/satellite-land-cover-segmentation
cd satellite-land-cover-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download EuroSAT dataset (~90MB, auto-extracted)
python src/download_data.py

# 4. Train the model
python src/train.py

# 5. Evaluate and generate visualisations
python src/evaluate.py
```

---

## Dataset — EuroSAT

| Property | Value |
|:---------|:------|
| Source | Sentinel-2 satellite (ESA Copernicus) |
| Images | 27,000 patches |
| Image size | 64 × 64 px |
| Channels | RGB (3-band) |
| Classes | 10 land cover types |
| Split | 75% train / 15% val / 10% test |

---

## Architecture — U-Net

```
Input [B, 3, 64, 64]
     │
     ▼
Encoder (ResNet34, pretrained on ImageNet)
  → Progressive downsampling: 64→32→16→8→4
     │
     ▼
Bottleneck (deepest feature representation)
     │
     ▼
Decoder (transposed convolutions + skip connections)
  → Progressive upsampling back to 64×64
     │
     ▼
Global Average Pooling → [B, num_classes]
     │
     ▼
CrossEntropyLoss → 10-class prediction
```

Skip connections are the key U-Net innovation — they pass spatial detail from the encoder directly to the decoder, preserving fine-grained boundaries.

---

## Connection to Remote Sensing Work

This project is part of a broader geospatial ML pipeline:

| Project | Task | Method |
|:--------|:-----|:-------|
| Land Price Prediction | Regression on land value | NDVI features + Scikit-learn |
| Soil Organic Carbon | Regression on SOC levels | Multi-spectral fusion + GEE |
| **This project** | Land cover classification | U-Net deep learning |

---

## References

- Ronneberger et al. (2015) — *U-Net: Convolutional Networks for Biomedical Image Segmentation* — [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- Helber et al. (2019) — *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification* — [arXiv:1709.00029](https://arxiv.org/abs/1709.00029)
- [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch)

---

## Tech Stack

`Python` · `PyTorch` · `segmentation-models-pytorch` · `EuroSAT` · `U-Net` · `ResNet34` · `Google Earth Engine` · `QGIS`
