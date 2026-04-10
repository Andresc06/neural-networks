# Assignment 7: Neural Networks (Obesity dataset)

## Overview

This repository contains code for an assignment that builds, evaluates and documents a multi-class neural network classifier on an obesity dataset. The project includes data loading, preprocessing (encoding, scaling, correlation analysis), a simple feed-forward neural network using TensorFlow/Keras, and evaluation artifacts (classification report and confusion matrix).

## What this project does

- Load the raw CSV (`obesity_data.csv`) and perform basic cleaning (replace `?`, drop duplicates).
- Encode categorical features (one-hot), scale numerical features, and remove highly correlated features.
- Encode the target (obesity classes) to integer labels and save `train_*.csv` and `test_*.csv`.
- Train a feed-forward neural network (softmax output) and evaluate performance with accuracy, classification report, and a labeled confusion matrix PNG.

## Repository structure

```
├── README.md
├── config.py           # hyperparameters and file names (test size, scaler, model sizes)
├── dataload.py         # (optional) helper to load or inspect raw data
├── dataprocessing.py   # data cleaning, encoding, scaling, correlation, train/test split
├── functions.py        # helper functions: visualization, scaler wrapper, etc.
├── model.py            # builds, trains and evaluates the Keras model
└── silenceStdError     # context manager to silence stderr (e.g. TF messages)
```

---

## ⚙️ Installation

### Dependencies

* Python 3.8+
* Libraries:
  - pandas
  - numpy
  - scikit-learn
  - matplotlib
  - seaborn
  - tensorflow
  - ucimlrepo (for dataset download)

### Setup Instructions

1. Clone the repository:
    ```bash
    git clone <repo_url>
    cd neural-networks-Andresc06
    ```

2. Create virtual environment (optional) and install dependencies:

   ```bash
   python3 -m venv .venv/     # Optional
   source .venv/bin/activate  # Optional
   pip install pandas numpy scikit-learn matplotlib seaborn tensorflow ucimlrepo silence_tensorflow
    ```

3. Run preprocessing and modeling scripts:

    ```bash
    python dataload.py           # (optional) fetches dataset from UCI repo
    python dataprocessing.py     # cleans, scales, splits -> creates train_/test_ CSVs
    python model.py              # builds, trains and evaluates the model
    ```

## Configuration (edit `config.py`)

Important parameters in `config.py`:

- `TESTSIZE` — proportion of data reserved for the test set (default 0.2).
- `SCALER` — which scaler is used in preprocessing (`standard`, `minmax01`, `minmax-11`).
- `HIDDEN1`, `HIDDEN2` — size of the neural network hidden layers.
- `OUTPUTS` — number of output classes (set automatically to the dataset, but present in config).
- `OPTIMIZER`, `METRICS`, `EPOCHS`, `BATCHSIZE` — training parameters.

    ```bash
    TESTSIZE = 0.2
    RANDOMSTATE = 42
    SCALER = 'standard'
    HIDDEN1 = 32
    HIDDEN2 = 16
    OUTPUTS = 7
    OPTIMIZER = 'adam'
    METRICS = ['accuracy']
    EPOCHS = 50
    BATCHSIZE = 16
    ```

## Results

* Cleaned CSV files: `cleaned_*.csv`.
* Train/test splits: `train_*.csv`, `test_*.csv`.
* Correlation matrices: `*_correlation_matrix.csv` and heatmap PNGs.
* Console output: classification reports, accuracy scores, and feature importances.
* Confusion matrix PNG: `confusion_matrix.png`.

---

## Author

- **Andres Contreras Alvarez**

## References

* [UCI Machine Learning Repository – Obesity Dataset](https://archive.ics.uci.edu/ml/datasets/Obesity)

## 📜 License

This repository is provided for educational purposes.

