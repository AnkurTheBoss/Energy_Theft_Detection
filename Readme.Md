# Electricity Theft Detection

A machine learning project for detecting electricity theft (non-technical losses) from smart meter time-series consumption data. The dataset spans daily readings from January 2014 to October 2016, and the task is binary classification — flagging consumers as normal (0) or fraudulent (1).

---

## Dataset

- **Source:** `data set.csv.zip`
- **Shape:** ~1034 daily consumption columns + `CONS_NO` (consumer ID) + `FLAG` (label)
- **Label:** `FLAG = 1` indicates suspected electricity theft, `FLAG = 0` is normal usage
- **Class imbalance:** ~91.5% normal vs ~8.5% theft cases

---

## Pipeline

1. **Preprocessing**
   - Drop the `CONS_NO` identifier column
   - Linear interpolation along the time axis to fill missing readings
   - Min-Max normalization and Z-score standardization

2. **Feature Engineering / Dimensionality Reduction**
   - PCA applied to reduce the high-dimensional time-series into principal components

3. **Train/Test Split**
   - Standard train/test split with stratification to handle class imbalance

4. **Imputation (before model training)**
   - `SimpleImputer` with median strategy applied to handle any remaining NaNs

5. **Classification Models**
   - K-Nearest Neighbors (KNN)
   - Gaussian Naive Bayes
   - Decision Tree (entropy criterion)
   - Random Forest (10 estimators, entropy criterion)
   - XGBoost

---

## Results

All models were evaluated on the same test set (8,475 samples). Given the heavy class imbalance, overall accuracy is misleadingly high — fraud recall is the more meaningful metric.

| Model              | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 |
|--------------------|----------|-----------------|--------------|----------|
| KNN (k=3)          | 81%      | 0.22            | 0.50         | 0.31     |
| Naive Bayes        | 91%      | 0.36            | 0.09         | 0.15     |
| Decision Tree      | 87%      | 0.24            | 0.26         | 0.25     |
| Random Forest      | 92%      | 0.56            | 0.08         | 0.14     |
| **XGBoost**        | **92%**  | **0.59**        | **0.19**     | **0.29** |

> **Note:** XGBoost and Random Forest achieve the highest overall accuracy but struggle with recall on the minority fraud class. KNN achieves the best fraud recall (0.50) at the cost of lower overall accuracy. Techniques like SMOTE oversampling or threshold tuning could improve fraud recall significantly.

---

## Requirements

```
numpy
pandas
scipy
scikit-learn
xgboost
```

Install with:

```bash
pip install numpy pandas scipy scikit-learn xgboost
```

---

## Usage

Open and run `project.ipynb` in Jupyter Notebook or JupyterLab. Ensure `data set.csv.zip` is in the same directory.

```bash
jupyter notebook project.ipynb
```

---

## Key Observations

- The dataset is heavily imbalanced (~8.5% fraud), making raw accuracy a poor metric in isolation.
- KNN is the best model for catching fraud cases (highest recall), but generates more false positives.
- Tree-based models (Random Forest, XGBoost) are more conservative and precise but miss a large portion of actual theft.
- Depending on the use case, a model prioritizing recall (KNN or a threshold-adjusted XGBoost) would be more operationally useful for fraud detection.
