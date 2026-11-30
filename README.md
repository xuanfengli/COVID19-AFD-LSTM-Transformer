# COVID-19 Epidemic Forecasting Using AFD–LSTM–Transformer

## Overview

This repository provides the implementation of a hybrid deep learning framework for COVID-19 epidemic time-series forecasting based on Adaptive Fourier Decomposition (AFD), Long Short-Term Memory (LSTM), and Transformer-based self-attention.

The framework integrates adaptive signal decomposition with complementary temporal feature extraction to model nonlinear and non-stationary epidemic time series. It supports multi-series forecasting, recursive prediction, and quantitative performance evaluation.

## Framework

The proposed implementation consists of the following components:

- **Adaptive Fourier Decomposition (AFD):** Decomposes epidemic time series into multiple frequency components.
- **LSTM branch:** Captures sequential temporal dependencies and epidemic trends.
- **Self-attention branch:** Uses positional encoding and multi-head self-attention to capture temporal dependencies.
- **Feature fusion:** Combines LSTM and attention features to generate forecasting outputs.
- **Recursive forecasting:** Generates multi-step forecasts using previously predicted values.

## Repository Structure

```text
COVID19-AFD-LSTM-Transformer/
│
├── README.md
├── AFD-LSTM-Transformer.py
├── AFD.py
├── requirements.txt
│
├── data/
│   └── README.md
│
└── results/
    └── README.md
```

## Requirements

- Python >= 3.10
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- OpenPyXL

Install the required packages:

```bash
pip install numpy pandas scikit-learn torch openpyxl
```

The AFD implementation must also be available through `AFD.py`, which provides the `conv_AFD` and `component_AFD` functions.

## Input Data

The program accepts Excel files (`.xlsx`) containing daily epidemic observations.

The input file should include:

- A date column (default: `date`).
- One or more numerical columns representing daily epidemic case counts.

Example:

| date | Beijing | Guangzhou | Shanghai |
|---|---:|---:|---:|
| 2022-01-01 | 10 | 15 | 8 |
| 2022-01-02 | 12 | 18 | 11 |
| 2022-01-03 | 15 | 20 | 13 |

Missing values in the numerical time-series columns must be handled before execution.

## Model Configuration

The default configuration is as follows:

| Parameter | Default value |
|---|---:|
| Window size | 32 |
| Number of AFD components | 6 |
| Hidden size | 64 |
| LSTM layers | 2 |
| Attention heads | 4 |
| Dropout | 0.2 |
| Batch size | 32 |
| Training epochs | 30 |
| Learning rate | 0.001 |
| Training ratio | 0.70 |
| Random seed | 42 |

## Usage

Run the forecasting program:

```bash
python AFD-LSTM-Transformer.py \
    --excel data/epidemic_data.xlsx \
    --date-column date \
    --train-ratio 0.70 \
    --epochs 30 \
    --window-size 32 \
    --n-imfs 6 \
    --seed 42 \
    --output results/prediction_result.xlsx
```

The first 70% of observations are used for model training, while the remaining 30% are used for recursive forecasting.

## Output

The program generates an Excel file containing two worksheets:

- **Predictions:** Historical observations and recursively generated forecasts.
- **Metrics:** Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) for each time series.

## Citation

If you use this code in your research, please cite the associated publication:

[The manuscript citation will be added after publication.]
