# ADEPT: Analytical Deep-learning Energy and Performance Time-estimator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch Version](https://img.shields.io/badge/pytorch-2.4+-ee4c2c.svg)](https://pytorch.org/)

**ADEPT** is a comprehensive analytical framework for predicting the per-step training time and average system power of diverse Deep Learning (DL) workloads on GPU-based systems. It is the official artifact for our paper:

This repository contains the source code for the `ADEPT` framework, the scripts to run the empirical benchmarks for calibration, the parameter fitting engine, and the empirical dataset used in our study.

## Table of Contents
- [Overview](#overview)
- [Framework Architecture](#framework-architecture)
- [Key Features](#key-features)
<!-- - [Repository Structure](#repository-structure) -->
- [Setup and Installation](#setup-and-installation)
- [Getting Started: Making a Prediction](#getting-started-making-a-prediction)
- [Advanced Usage: Fitting the Model to Your Data](#advanced-usage-fitting-the-model-to-your-data)
<!-- - [Reproducing Paper Results](#reproducing-paper-results) -->
<!-- - [Citing Our Work](#citing-our-work) -->
- [License](#license)

## Overview

The escalating scale of DL models has made performance and energy consumption critical concerns. `ADEPT` addresses this by providing a robust, interpretable, and accurate analytical model that bridges the gap between high-level DL model descriptions and their concrete hardware execution characteristics. Instead of relying on black-box machine learning or overly simplistic roofline models, `ADEPT` performs a detailed, hierarchical characterization of the workload and applies an architecturally-aware performance model.

Our final model achieves a **~4.4% combined Mean Absolute Percentage Error (MAPE)** for time and power prediction across a diverse suite of six advanced DL models (CNNs, Transformers, LLMs) on NVIDIA A100 GPUs.

## Framework Architecture

`ADEPT`'s methodology is built on two primary pillars:

1.  **Workload Characterization (`workload_calculator.py`):** A handler-based engine that recursively decomposes a PyTorch model into its fundamental operations. It quantifies FLOPs (categorized by type), memory access volumes (AMP-aware), kernel counts, and novel structural **`eff_features`** like FLOP-weighted average GEMM dimensions.

2.  **Performance & Energy Prediction (`analytics_energy.py`):** A parametric model that projects the workload profile onto a specific hardware configuration. It models step time as a function of compute, memory, communication, and system overheads, and incorporates an `arctan`-based saturation function to model the non-linear scaling of hardware efficiency with operator dimensions.

![ADEPT Workflow](images/energy_modeling_framework_V4.png)
*Figure 1: High-level workflow of the ADEPT framework, from user inputs to final predictions, including the empirical calibration loop.*

## Key Features

- **High Predictive Accuracy:** ~4.4% combined MAPE for time and power across diverse workloads.
- **Interpretability:** Provides insights into performance bottlenecks through its parametric design and specialized scalars.
- **Architectural Awareness:** Models hardware efficiency saturation and includes targeted scalars for architectures like ALBERT (memory patterns) and for specific precisions (BF16).
- **Extensibility:** The handler-based architecture allows for easy extension to new DL operators, models, and hardware platforms (with re-calibration).
- **Comprehensive Workload Accounting:** Includes detailed modeling of FWD/BWD passes, optimizer steps (AMP-aware), and communication overheads.


## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/[YourUsername]/ADEPT.git # YourUsername to be updated after reviews decision
    cd ADEPT
    ```

2.  **Create a Conda/Virtual Environment (Recommended):**
    ```bash
    conda create -n adept_env python=3.10 -y
    conda activate adept_env
    ```

3.  **Install Dependencies:**
    *   Install a compatible version of PyTorch for your CUDA setup (our work used v2.4.1 with CUDA 12.2). Visit the [PyTorch website](https://pytorch.org/get-started/locally/) for specific commands.
    *   Install other required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Getting Started: Making a Prediction

You can use `run.py` to make predictions for any of the models defined in `analytics/benchmark_config2.py` using our final calibrated parameters.

**Example: Predict performance for ResNet50 on 1 GPU with TF32 precision.**

```bash
python run.py --models resnet50 --gpus 1 --precisions tf32
```
**Example: Predict for multiple models on multiple GPU configurations.**

```bash
python run.py --models tinyllama albert --gpus 1 4 --precisions mixed_bf16
```

The script will use the pre-fitted LEARNED_GLOBAL_PARAMETERS_OPTION_A defined in run.py and output a CSV file with detailed predictions.

## Advanced Usage: Fitting the Model to Your Data

If you have a new set of empirical measurements for a different hardware platform or a new set of benchmarks, you can re-fit the ADEPT hardware parameters.
**1. Prepare Your Empirical Data:** Create a CSV file with the same format as data/master_comparison_table_...csv, containing `model_name`, `gpu_config`, `precision`, `emp_time_per_step_s`, and e`mp_avg_power_w` for your measured runs.

**2. Update Configuration:** Modify `EMPIRICAL_DATA_CSV_PATH` in `analytics/prepare_and_fit_regression.py` to point to your new CSV file.
Ensure the model configurations in `analytics/benchmark_config2.py` match those used to generate your empirical data.

**3. Run the Fitting Process:**

```bash
cd analytics
python prepare_and_fit_regression.py
```

This process is computationally intensive and can take several hours depending on your machine. It uses scipy.optimize.differential_evolution to find the optimal set of HardwareParams. The final fitted parameter set will be printed to the console.


## License
This project is licensed under the MIT License. See the LICENSE file for details.

