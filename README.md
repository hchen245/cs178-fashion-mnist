# CS178 Final Project — Fashion-MNIST

## 1. Project Overview

This project investigates and compares different machine learning classification algorithms on the Fashion-MNIST dataset for UCI CS178: Machine Learning and Data Mining.

We will compare three classifiers:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Multilayer Perceptron (MLP)

Our goal is to evaluate classification performance, investigate the effects of hyperparameters, and analyze common misclassification patterns.

## 2. Dataset

**Fashion-MNIST (Zalando Research)**

Official GitHub Repository:
https://github.com/zalandoresearch/fashion-mnist

Original Paper:
https://arxiv.org/abs/1708.07747

Dataset Information:
- 70,000 grayscale images
- Image size: 28 × 28 pixels
- 10 clothing categories
- 60,000 official training images
- 10,000 official test images

We will use the following data split:

| Dataset | Samples | Purpose |
|---|---:|---|
| Training | 48,000 | Model training |
| Validation | 12,000 | Hyperparameter tuning |
| Test | 10,000 | Final evaluation only |

All members must use the same data split and preprocessing steps, defined in `src/data_utils.py`.

**Important:** Do not use the test set for hyperparameter tuning.

## 3. Project Structure

```text
cs178-fashion-mnist/
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_data_logreg.ipynb       # Member A
│   ├── 02_knn.ipynb               # Member B
│   ├── 03_mlp.ipynb               # Member C
│   └── 04_evaluation.ipynb        # Member D
│
├── src/
│   └── data_utils.py              # Shared preprocessing
│
├── results/
│   ├── logreg_results.csv
│   ├── knn_results.csv
│   └── mlp_results.csv
│
├── figures/                       # Plots and visualizations
└── report/                        # Final PDF report
```

Some files will be created as the project progresses.

## 4. Task Distribution

### Member A — Data Preprocessing + Logistic Regression

**Files:**
- `notebooks/01_data_logreg.ipynb`
- `src/data_utils.py`
- `results/logreg_results.csv`

**Tasks:**
- Load and preprocess Fashion-MNIST.
- Create reproducible training and validation splits.
- Visualize sample images and class distribution.
- Implement Logistic Regression.
- Tune regularization parameter C.
- Write the Data Description and Logistic Regression sections.

**Note:** Please complete and push `src/data_utils.py` early so everyone can use the same preprocessing pipeline.

### Member B — KNN

**Files:**
- `notebooks/02_knn.ipynb`
- `results/knn_results.csv`

**Tasks:**
- Implement KNN using scikit-learn.
- Compare different K values and weighting methods.
- Evaluate validation accuracy.
- Generate hyperparameter comparison plots.
- Write the KNN methodology and results sections.

### Member C — MLP Neural Network

**Files:**
- `notebooks/03_mlp.ipynb`
- `results/mlp_results.csv`

**Tasks:**
- Implement MLP using scikit-learn.
- Compare different hidden-layer architectures.
- Tune regularization parameters.
- Analyze validation accuracy and potential overfitting.
- Generate comparison plots.
- Write the MLP methodology and results sections.

### Member D — Model Evaluation + Error Analysis

**Files:**
- `notebooks/04_evaluation.ipynb`
- `figures/`
- `report/`

**Tasks:**
- Collect the best configurations from Members A, B, and C.
- Coordinate final model training and test evaluation.
- Compare accuracy, precision, recall, and F1-score.
- Generate confusion matrices.
- Analyze misclassified examples.
- Write the overall Results and Insights sections.
- Compile the final report with contributions from all members.

All members are responsible for reviewing the final report.

## 5. Environment Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/hchen245/cs178-fashion-mnist.git
cd cs178-fashion-mnist
```

### Step 2: Install Dependencies

Make sure Python is installed.

```bash
python -m pip install -r requirements.txt
```

### Step 3: Load the Dataset

The dataset can be loaded using TensorFlow/Keras:

```python
from tensorflow.keras.datasets import fashion_mnist

(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
```

For experiments, use the shared preprocessing functions in `src/data_utils.py` once they are available.

## 6. GitHub Collaboration Workflow

We will work directly on the `main` branch since each member is responsible for separate files.

### Before Starting Work

Always pull the latest changes:

```bash
git pull origin main
```

### After Finishing Your Work

Stage only the files you worked on.

For example, Member B:

```bash
git add notebooks/02_knn.ipynb results/knn_results.csv
git commit -m "Complete KNN experiments"
git pull --rebase origin main
git push origin main
```

For other members, replace the file paths and commit message with your own.

### Collaboration Rules

- Always pull the latest changes before starting work.
- Work primarily on your assigned files.
- Avoid editing another member's notebook without coordinating first.
- Commit your changes with descriptive messages.
- Pull/rebase before pushing to avoid conflicts.
- Never force-push to `main`.
- Notify the group when shared preprocessing code or important results are updated.

If Git reports a merge conflict, resolve it before pushing.

## 7. Experimental Guidelines

To ensure fair comparisons:

- Use the same training and validation splits.
- Use consistent preprocessing.
- Set a fixed random seed (`random_state=42`).
- Use validation performance for hyperparameter selection.
- Evaluate selected models on the test set only at the final stage.
- Record all hyperparameters and experimental results.
- Document library versions and important experimental settings.

## 8. Final Report

The final report should be approximately 4–5 pages and follow the required section order:

1. Summary
2. Data Description
3. Classifiers
4. Experimental Setup
5. Experimental Results
6. Insights
7. Contributions

Each member should write the sections related to their assigned work.

The final report will be exported as a PDF and stored in `report/`.

## 9. References

- Fashion-MNIST Official Repository: https://github.com/zalandoresearch/fashion-mnist
- Fashion-MNIST Original Paper: https://arxiv.org/abs/1708.07747
- Scikit-learn Documentation: https://scikit-learn.org/stable/
