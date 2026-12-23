# Credit Card Fraud Detection Using Deep Learning

## Overview

This project explores the detection of fraudulent credit card transactions using machine learning and deep learning techniques. Working with a highly imbalanced financial transaction dataset, the objective was to identify fraudulent activity while balancing fraud detection performance against false-positive predictions.

A Multilayer Perceptron (MLP) was developed using PyTorch, incorporating class weighting, dropout, and weight decay to address class imbalance and improve model generalization.

## Dataset

- **Total records:** 283,726 transactions (after duplicate removal)
- **Features:** 30 input features
- **Target:** Binary classification (legitimate vs. fraudulent transactions)
- **Challenge:** Significant class imbalance between legitimate and fraudulent transactions.

## Model & Approach

- Data preprocessing and exploratory analysis.
- Addressing class imbalance through weighted loss.
- Building a Multilayer Perceptron using PyTorch.
- Applying dropout and weight decay for regularization.
- Evaluating performance using precision, recall, F1-score, and ROC-AUC.
- Comparing model configurations and examining precision-recall trade-offs.

## Results

| Metric | Performance |
|---|---:|
| Recall | 87.32% |
| ROC-AUC | 0.9634 |
| F1-score | 0.2168 |
| Precision | 12.38% |

## Key Takeaway

The project highlights the challenges of fraud detection in highly imbalanced datasets, where maximizing recall must be balanced against false-positive alerts. It demonstrates the importance of selecting evaluation metrics based on the practical costs of different classification errors.

## Technologies

Python · PyTorch · pandas · NumPy · scikit-learn · Matplotlib
