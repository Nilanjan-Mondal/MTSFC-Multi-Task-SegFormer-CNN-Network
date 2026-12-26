# MTSFC: Multi-Task SegFormer-CNN Network

### Simultaneous Pothole Localization and Depth Estimation

MTSFC is a multi-task deep learning framework designed for
pothole segmentation and monocular depth estimation using
a single RGB image.

The repository includes the original model architecture,
trained checkpoints, experimental results, a FastAPI
inference backend, and an interactive React-based research
workbench.

## Model Architecture

The proposed framework combines a shared SegFormer-B0
encoder with two task-specific prediction heads:

- All-MLP decoder for binary pothole segmentation.
- Lightweight CNN head for dense depth estimation.

Both tasks use shared hierarchical feature representations.

The model requires only RGB imagery during inference.

![MTSFC Architecture](frontend/public/research/architecture.png)

## Research Dataset

The model was developed using the PothRGBD dataset,
containing 1,000 RGB-D samples.

| Dataset split | Proportion | Nominal samples |
|---|---:|---:|
| Training | 70% | 700 |
| Validation | 15% | 150 |
| Testing | 15% | 150 |

The complete original dataset is not included in this
repository. Actual unique sample counts may differ from
the nominal split because of duplicate timestamp matching.

## Reported Research Performance

The following values are reported in the research paper.

### Segmentation Performance

| Metric | Reported result |
|---|---:|
| Pixel Accuracy | 93.55% |
| Precision | 89.23% |
| Recall | 84.64% |
| Dice Score / F1 | 86.87% |
| Intersection over Union | 76.79% |
| ROC-AUC | 97.58% |

### Depth Estimation

| Metric | Reported result |
|---|---:|
| MAPE | 15.22% |
| Normalized RMSE | 16.79% |
| Within 5 cm | 27.87% |
| Within 10 cm | 49.66% |
| Within 20 cm | 80.25% |

Reported paper metrics and archived experimental CSV
metrics should be interpreted according to their respective
definitions and aggregation procedures.

## Qualitative Results

![Qualitative Results](frontend/public/research/qualitative.png)

Representative segmentation and depth estimation outputs
reproduced from the research paper.

## Ground-Truth Comparison

![Ground Truth Comparison](frontend/public/research/depth-comparison.png)

Comparison of ground-truth depth, predicted depth and
absolute percentage error.

## Interactive Research Workbench

The application provides:

- Research overview and model architecture.
- RGB image upload and camera-based image capture.
- Pothole segmentation and probability maps.
- Pixel-wise depth estimation.
- Interactive 3D depth surface visualization.
- Horizontal and vertical depth profiles.
- Optional ground-truth comparison.
- Downloadable prediction outputs.
- Reported research performance.
- Local project configuration.

## Technology Stack

| Component | Technology |
|---|---|
| Deep learning | PyTorch |
| Encoder | SegFormer-B0 |
| Depth estimation | CNN |
| Backend | FastAPI |
| Frontend | React and Vite |
| Visualization | Plotly |
| Image processing | OpenCV and NumPy |

## Repository Structure

```text
backend/         FastAPI backend and inference engine
frontend/        Interactive research workbench
original_model/  Original architecture and evaluator
  checkpoints/   Trained model weights
  results/       Archived experimental results
tests/           Verification and testing utilities
```

## Installation

### Prerequisites

- Python 3.11 or 3.12 recommended
- Node.js and npm
- Git
- CPU or compatible CUDA-enabled GPU

### Clone the Repository

```bash
git clone https://github.com/Nilanjan-Mondal/MTSFC-Multi-Task-SegFormer-CNN-Network.git
cd MTSFC-Multi-Task-SegFormer-CNN-Network
```

### Install Python Dependencies

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Build the Frontend

```powershell
cd frontend
npm ci
npm run build
cd ..
```

### Launch the Application

```powershell
.\.venv\Scripts\python.exe run.py
```

Open the application at:

http://127.0.0.1:8000

The first model initialization may require internet access
to retrieve the pretrained SegFormer configuration and
weights before loading the original trained checkpoints.

## Model Checkpoints

The inference pipeline uses two original trained checkpoints:

- `best_seg_model.pth`
- `best_model.pth`

The checkpoints are loaded without retraining or modifying
their learned parameters.

## Scientific Interpretation and Limitations

The depth estimation branch predicts learned camera-relative
depth targets from monocular RGB images.

These predictions should not be interpreted directly as
calibrated physical pothole depression, width, area or volume.

Accurate physical measurements require additional geometric
information, camera calibration and identification of the
surrounding road reference surface.

The displayed three-dimensional surfaces represent predicted
depth values over image coordinates rather than calibrated
physical 3D reconstructions.

## Research Paper

**MTSFC: Multi-Task SegFormer-CNN Network for Simultaneous
Pothole Localization and Depth Estimation**

Authors:

Subhojit Paul, Buddhadeb Pradhan, Nilanjan Mondal,
Debjeet Banerjee, Sukalyan Goswami, Arijit Ganguly
and Ranodip Ghosh.

[Read the research paper](frontend/public/research/MTSFC-paper.pdf)

## Acknowledgements

The research work uses the PothRGBD dataset and the
SegFormer architecture for joint pothole localization
and depth estimation.

## License and Usage

Use and redistribution of the source code, trained weights,
research paper and dataset-derived materials are subject to
their respective ownership and applicable permissions.