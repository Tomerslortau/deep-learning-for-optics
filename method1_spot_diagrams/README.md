# Method1_Spot_Diagrams

A deep learning framework for optical misalignment diagnostics in multi-lens imaging systems using ray-traced spot diagrams.

## Overview

This project implements a deep learning-based approach for diagnosing misalignments in multi-element lens systems using ray-traced spot diagrams. The system can predict five-degree-of-freedom (5-DOF) errors in a 6-lens photographic prime, achieving a mean absolute error of 0.031 mm in lateral translation and 0.011° in tilt.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Tomerslortau/deep-learning-for-optics.git
cd Method1_Spot_Diagrams
```

2. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate dloptics
```

## Data Generation

To generate spot diagram datasets, use the scripts in the `spot_diagram_generation/dataset_generation` directory:

```bash
python -m spot_diagram_generation.dataset_generation.make_spot_bare_dataset --function patent_original --N 500000 --name stacked_patent --seed_samples 0
```

Parameters:
- `--function`: Optical system configuration (patent_original)
- `--N`: Number of samples to generate
- `--name`: Base name for the dataset files
- `--seed_samples`: Random seed for reproducibility

The generated dataset will include:
- Spot diagrams for two wavelengths (450 nm and 550 nm)
- Two detector planes (16 mm and 26 mm behind last surface)
- 400 rays per sample from 2×2 field points
- 5-DOF misalignment parameters for each lens element

## Training

To train the model:

```bash
python train.py --model_type patent --resume False
```

Parameters:
- `--model_type`: Type of model to train (patent or panasonic)
- `--resume`: Whether to resume training from a checkpoint

The training process includes:
- Automatic learning rate scheduling with patience=5
- Checkpoint saving every 10 epochs
- Progress tracking
- Validation metrics computation

Training configuration parameters are defined in the DEFAULT_CONFIG dictionary in train.py, including:
- Batch size: 250
- Learning rate: 1e-5
- Number of epochs: 1000
- Hidden layer size: 2048

## Evaluation

To evaluate a trained model:

```bash
python evaluate_model.py --model models/patent_model_L1-loss_[timestamp].pt --input path/to/test_sample.npz
```

Parameters:
- `--model`: Path to the trained model checkpoint
- `--input`: Path to the input data file for evaluation

The evaluation provides:
- Mean absolute error
- Maximum absolute error
- Standard deviation of errors
- Comparison between predicted and real values

## Dependencies

The project requires:
- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- CUDA 11.8 (for GPU support)

All dependencies are specified in `environment.yml`.

