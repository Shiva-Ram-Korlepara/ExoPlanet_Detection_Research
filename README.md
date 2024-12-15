# AstroNet (K2 Exoplanet Pipeline)

This repository contains scripts and models for detecting exoplanets in Kepler K2 lightcurve data. The architecture uses a multi-branch convolutional neural network designed to handle different temporal scales and stellar parameters simultaneously.

## Model Performance

The current model achieves ~92% validation recall on the K2 dataset. 
False negatives are heavily penalized during training to prioritize candidate detection.

### Architecture Overview
The model takes 4 inputs:
1. **Global View:** 1D CNN with attention pooling to capture long-term periodic structures (3,954 steps).
2. **Local View:** 1D CNN focusing on the 201-timestep window of the primary transit event.
3. **FFT View:** 1D CNN on the Fast Fourier Transform (1,977 steps) to capture periodicity.
4. **Stellar Params:** Dense layers processing stellar radius, mass, and temperature.

These branches are concatenated and passed through fully connected layers for the final prediction.

## Repository Contents

- `train_eval.py`: The main training script. Includes data preprocessing, model definition, and the training loop.
- `Train_AstroNet.ipynb`: Jupyter notebook version of the training pipeline.
- `Inference_AstroNet.ipynb`: Notebook for loading weights and running inference on new data.
- `best_astronet.keras`: Model weights (not included in repo, must be downloaded/generated).

## Usage

For inference, place the `.keras` file in the root directory and use `Inference_AstroNet.ipynb`. We recommend loading weights using `model.load_weights()` rather than `load_model()` to avoid cross-version serialization issues.
