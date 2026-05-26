# Heart Disease Predictor

A machine learning project that predicts the likelihood of heart disease from clinical patient data, deployed as a Flask web application. Includes a model comparison across three classical ML algorithms and a deep learning extension using a Variational Autoencoder for latent-space classification.

## Overview

This project explores heart disease prediction from two angles:

1. **Classical ML approach** — train and compare Logistic Regression, Random Forest, and XGBoost classifiers on the UCI Cleveland heart disease dataset, then deploy the best model as a web app where a user enters 13 clinical features and receives a prediction with a confidence score.
2. **Deep learning extension** — use a Variational Autoencoder (VAE) to learn a 2-dimensional latent representation of patient features, then train a downstream classifier on those embeddings to compare unsupervised representation learning against direct supervised models.

## Results

Models were trained on an 80/20 stratified split of the UCI Cleveland heart disease dataset (297 samples, 13 features).

| Model | Test Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** | **91.7%** | **0.953** |
| Random Forest | 86.7% | 0.952 |
| XGBoost | 83.3% | 0.946 |
| VAE → Logistic Regression (2D latent space) | 80.0% | 0.911 |

**Logistic Regression was selected as the deployed model.** With only ~300 samples and largely linear relationships between features and the target, the simpler model generalized better than the tree-based methods. The VAE underperformed the classical models because aggressive dimensionality reduction (13 → 2) discarded class-discriminative signal during unsupervised training — an instructive result that demonstrates the tradeoff between representation compactness and downstream task performance.

## Tech Stack

- **Python 3.10+**
- **scikit-learn** — Logistic Regression, Random Forest, preprocessing, evaluation
- **XGBoost** — gradient-boosted tree comparison
- **TensorFlow / Keras** — Variational Autoencoder
- **Flask** — web app backend
- **Bootstrap 5** — frontend form styling
- **pandas, numpy, matplotlib, seaborn** — data handling and visualization

## Repository Structure

```
heart-disease-predictor/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── heart.csv                  # UCI Cleveland heart disease dataset
│
├── notebooks/
│   ├── 01_model_comparison.ipynb  # EDA, train/test split, model comparison
│   └── 02_vae_exploration.ipynb   # Variational Autoencoder + latent classification
│
├── app/
│   ├── app.py                     # Flask application
│   ├── model.pkl                  # Trained Logistic Regression model
│   ├── scaler.pkl                 # Fitted StandardScaler
│   └── templates/
│       └── index.html             # Bootstrap-styled prediction form
│
└── docs/
    └── report.pdf                 # Project write-up
```

## Getting Started

### Prerequisites

- Python 3.10 or higher
- pip

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/JMParise/heart-disease-predictor.git
cd heart-disease-predictor
pip install -r requirements.txt
```

### Running the Web App

```bash
cd app
python app.py
```

Then open `http://127.0.0.1:5000` in your browser. Fill in the 13 clinical features and submit to see a prediction with the model's confidence score.

### Reproducing the Model Comparison

Open the notebooks in Jupyter:

```bash
jupyter notebook notebooks/
```

Run `01_model_comparison.ipynb` end-to-end to retrain the classical models and regenerate `model.pkl` and `scaler.pkl`. Run `02_vae_exploration.ipynb` for the VAE experiment.

## Dataset

The project uses the [UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) with 13 clinical features:

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dL) |
| `fbs` | Fasting blood sugar > 120 mg/dL (1 = true) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (0–2) |
| `ca` | Number of major vessels colored by fluoroscopy (0–3) |
| `thal` | Thalassemia (0–3) |

**Target:** `condition` (0 = no heart disease, 1 = heart disease)

## Methodology

### Classical Models

Features were standardized using `StandardScaler` for Logistic Regression. Tree-based models (Random Forest, XGBoost) were trained on the unscaled features, since they are invariant to monotonic transformations. The 80/20 split was stratified on the target to preserve class balance.

### Variational Autoencoder

The VAE encoder compresses 13 input features through dense layers (32 → 16 units) into a 2-dimensional latent space parameterized by mean and log-variance vectors. The decoder mirrors this architecture (16 → 32 → 13). The model is trained for 50 epochs with the standard ELBO objective (reconstruction loss + KL divergence). After training, the encoder's mean vector is used as a feature embedding for a downstream Logistic Regression classifier.

## Disclaimer

This project is for educational purposes only. The model is trained on a small public research dataset and is **not** intended for clinical use or to inform any real medical decisions.

## Author

**Joseph Parise** — CS @ Fairfield University
- GitHub: [@JMParise](https://github.com/JMParise)