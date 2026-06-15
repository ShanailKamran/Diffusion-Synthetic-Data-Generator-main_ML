# Diffusion Synthetic Data Generator

A PyTorch-based **Diffusion Model** specifically tailored for generating high-quality synthetic tabular data. This project helps overcome data scarcity and privacy constraints by generating realistic synthetic samples that mirror the statistical properties of your original dataset.

## What's Included & Unique Features

This repository implements a complete diffusion process for tabular data generation with several standout features:

- **Custom Correlation Penalty Loss**: Unlike standard MSE loss, this model includes a unique correlation penalty that intelligently preserves the complex inter-feature relationships and covariance structures of the original datasets.
- **Sinusoidal Time Embeddings**: Implements sinusoidal position embeddings to help the denoising network effectively interpret the diffusion timesteps.
- **Denoising Neural Network**: A fully customized Multi-Layer Perceptron (MLP) with Layer Normalization and SiLU activations to iteratively denoise the data.
- **Cosine Annealing Learning Rate**: Smoothly decays the learning rate to help the model settle precisely without overshooting during training.
- **Automated Data Post-Processing**: Automatically scales and clips generated continuous data to match the original dataset's bounds, and appropriately rounds integer columns.

## Technology Stack

The project heavily relies on the following technologies:
- **PyTorch**: Core deep learning framework for the diffusion model, custom loss functions, and neural network architecture.
- **Pandas & NumPy**: For robust data manipulation and handling tabular structures.
- **Scikit-learn (Joblib)**: For saving/loading data scalers and inverse-transforming the generated synthetic data back to its original scale.

## Getting Started

1. Place your original dataset as a CSV (e.g., `nn.csv`).
2. Preprocess the data using the included preprocessing scripts.
3. Run `diff.py` to train the diffusion model and generate synthetic data (e.g., `nnn.csv`).

## Contributing
Feel free to fork the repository, open issues, or submit pull requests with improvements.
