# MyFraudProtects – Fraud Detection with Online Learning

This repository contains a Python script (fraud.py) that simulates real-time fraud detection on the Credit Card Fraud dataset using:

- Random Forest classifier
- SMOTE for handling class imbalance
- Time-based online learning simulation

## Project Overview

The script performs:

- Loading and sorting the dataset by transaction time
- Splitting data into sequential slices for online learning
- Training Random Forest on past slices and testing on the next slice
- Evaluating performance with Recall (fraud class) and ROC-AUC
- Visualizing stage-wise performance over time

## Requirements

- Python 3.8+
- Libraries:
  
      pip install pandas scikit-learn imblearn matplotlib seaborn

## How to Run

- Download the creditcard.csv dataset (from Kaggle)
- link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  
