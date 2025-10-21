# Deep Learning for Optical Misalignment Diagnostics

This repository provides two complementary implementations for predicting lens misalignments directly from optical data.

- **Method 1**: Spot diagrams (method1_spot_diagrams)
- **Method 2**: Images (method2_images)

Both methods target multi-element lens assemblies and support dataset generation, training, and evaluation.

---

## Repository Structure

```
.
├── method1_spot_diagrams/        # Spot-diagram pipeline: data generation, training, evaluation
├── method2_images/               # Image pipeline: preprocessing, training, evaluation
├── environment.yml               # Conda environment for Method 1 and shared tooling
└── README.md                     # This file
```

---

## Quick Start

### Option A: Conda environment for Method 1
```bash
conda env create -f environment.yml
conda activate dloptics
```

### Option B: Editable install for Method 2
```bash
cd method2_images
pip install -e .
```

This installs method2_images and its requirements from requirements.txt.

---

## Method 1: Spot Diagrams

A deep learning approach for diagnosing misalignments in multi-lens imaging systems using ray-traced spot diagrams.

### Capabilities
- Predicts five degrees of freedom per element: Δx, Δy, Δz, θₓ, θᵧ
- Trained on synthetic spot diagrams across wavelengths and sensor planes

### Data Generation
```bash
cd method1_spot_diagrams
python -m spot_diagram_generation.dataset_generation.make_spot_bare_dataset \
    --function patent_original \
    --N 500000 \
    --name stacked_patent \
    --seed_samples 0
```

### Key Settings
- Two wavelengths: 450 nm and 550 nm
- Two detector planes: image plane and a plane 10 mm behind it
- 400 rays per sample from a 2×2 grid of off-axis field points
- Element-wise 5-DOF misalignment parameters

### Training
```bash
python train.py --model_type patent --resume False
```

### Evaluation
```bash
python evaluate_model.py \
    --model models/patent_model_L1-loss_[timestamp].pt \
    --input path/to/test_sample.npz
```

### Dependencies
- Python, PyTorch, NumPy, Pandas, Matplotlib
- CUDA 11.8 for GPU support
- See environment.yml for full specification

---

## Method 2: Images

A deep learning approach for predicting misalignments directly from images. The pipeline uses PyTorch with HDF5-backed datasets and supports single or multi-GPU runs.

### Install
```bash
cd method2_images
pip install -e .
```

### Data Layout

#### 2lens/
- **images.hdf5**: 100 samples of 1-channel images at 1000×1000 generated with 3DOptix
  - Pixel values are intensity in W/m² (equal to 1e4 × W/cm²)
- **labels.hdf5**: shape (100, 2, 4) for two elements and four parameters (x, y, θₓ, θᵧ)
  - Uniform ranges: x, y ∈ (−2, 2), θₓ, θᵧ ∈ (−3, 3)

#### 6lens/
- **images.hdf5**: five datasets with 100 samples each at 400×400, 400×400, 1000×1000, 400×400, 400×400
- **labels.hdf5**: shape (100, 4, 4) for four elements and four parameters (x, y, θₓ, θᵧ)
  - Uniform ranges: x, y ∈ (−0.25, 0.25), θₓ, θᵧ ∈ (−3, 3)

### Training Script
```bash
python -u scripts/train.py --setup setup_2lens.json
```

### Script Features
- Trains or evaluates ResNet18 with Adam or AdamW
- Optional ReduceLROnPlateau scheduler
- Multi-GPU support with DDP
- First epoch is evaluation
- Saves loss curves and statistics

---

## Reproducibility Tips
- Fix `--seed_samples` in Method 1 and set seeds in Method 2 configs
- Record detector plane offsets and wavelengths used
- Save commit hashes and environment details

---

## Citation

```bibtex
@article{slor2025dloptics,
  title   = {Deep Learning for Optical Misalignment Diagnostics in Multi-Lens Imaging Systems},
  author  = {Tomer Slor and Dean Oren and Shira Baneth and Tom Coen and Haim Suchowski},
  journal = {arXiv preprint arXiv:2506.23173},
  year    = {2025},
  note    = {https://doi.org/10.48550/arXiv.2506.23173}
}
```

---

## License

MIT License  
Copyright (c) 2025
