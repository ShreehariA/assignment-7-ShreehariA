# **Multi-Class Model Selection using ROC and Precision-Recall Curves (DA5401 A7)**

**Student Name:** Shreehari Anbazhagan\
**Roll Number:** DA25C020

---

## **Project Overview**

This project focuses on advanced model selection in a multi-class classification environment using the UCI Landsat Satellite dataset. The primary objective is to compare a diverse set of classifiers by interpreting their **Receiver Operating Characteristic (ROC)** curves and **Precision-Recall Curves (PRC)**.

The analysis evaluates ten distinct models, including baseline classifiers, powerful ensemble methods, and specialized dummy classifiers designed to perform at or below the level of random chance. The core of the project is to use curve-based metrics like **Area Under the Curve (AUC)** and **Average Precision (AP)** to make a robust and well-justified model recommendation.

**Dataset:** [Landsat Satellite (Statlog) Data Set](https://archive.ics.uci.edu/dataset/147/landsat+satellite) (Downloaded via `ucimlrepo`)

---

## Folder Structure & Files

```
project-root/
│
├─ main.ipynb              # Core Jupyter Notebook with all code, analysis, and visualizations
├─ python-version          # Python version used for reproducibility
├─ pyproject.toml          # Project dependencies
├─ uv.lock                 # Locked dependency versions (for uv sync)
├─ Instructions/           # Assignment PDF (problem statement & instructions)
│  └─ DA5401 A7 Model Selection.pdf
└─ README.md               # This project summary
```

### Notes:

*   Run `uv sync` to install dependencies exactly as tested.
*   The dataset is downloaded automatically within the notebook using the `ucimlrepo` library, so no manual download is required.
*   Additional libraries like `xgboost` and `jinja2` may be required. They can be installed via pip: `pip install xgboost jinja2`.
*   The notebook is **self-contained**: all data loading, preprocessing, model training, and evaluation steps are reproducible.

---

## Dependencies

```python
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import cycle

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
```

---

## **Analysis Workflow**

The project is structured into a comprehensive model selection pipeline:

1.  **Data Preparation**: The Landsat dataset is loaded, features are standardized using `StandardScaler`, and the data is split into training and testing sets.
2.  **Part A: Baseline Evaluation**: Six initial models are trained (`KNN`, `Decision Tree`, `Dummy (prior)`, `Logistic Regression`, `Naive Bayes`, `SVC`). Their performance is evaluated using `Accuracy` and `Weighted F1-Score`.
3.  **Part B: ROC Analysis**: Multi-class ROC curves are generated for each model using a One-vs-Rest (OvR) approach with macro-averaging. The **Macro-Averaged AUC** is calculated and used to rank the models' ability to distinguish between classes.
4.  **Part C: PRC Analysis**: Multi-class Precision-Recall curves are generated. The **Macro-Averaged Average Precision (AP)** is calculated to evaluate model performance, which is particularly insightful for imbalanced classes.
5.  **Part D: Initial Recommendation**: The findings from the initial six models are synthesized, comparing rankings across all metrics to make a preliminary recommendation.
6.  **Brownie Points Task**:
    *   Two powerful ensemble models, **RandomForest** and **XGBoost**, are trained and evaluated.
    *   A `DummyClassifier(strategy='uniform')` is introduced to demonstrate a model with an AUC of 0.5 (no skill).
    *   A final experiment is conducted by inverting the prediction scores of a good model to successfully create a classifier with an **AUC < 0.5**, demonstrating a performance that is systematically worse than random.
7.  **Final Comprehensive Comparison**: All ten models are ranked in a final summary table to provide a definitive recommendation.

---

## **Key Findings**

The analysis revealed a clear hierarchy of model performance, with the advanced ensemble methods significantly outperforming the baseline classifiers.

*   **Ensemble Models Dominate**: `XGBoost` and `Random Forest` were the undisputed top performers, achieving the highest scores across all four key metrics (Accuracy, F1-Score, AUC, and AP).
*   **SVC and KNN as Strong Baselines**: Among the initial set of models, `Support Vector Machine` and `K-Nearest Neighbors` proved to be the most effective, delivering robust performance that was only surpassed by the ensemble methods.
*   **Demonstrating AUC < 0.5**: While a random `DummyClassifier` achieved an AUC of 0.5, we successfully created a model with an **AUC of 0.024** by inverting the prediction probabilities of a well-calibrated `LogisticRegression` model. This experiment confirmed that an AUC below 0.5 is achievable but requires a model that is systematically and consistently wrong.

| Model | Accuracy | Weighted F1-Score | Macro-AUC | Macro-AP |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost | 0.9145 | 0.9148 | 0.9875 | 0.9388 |
| Random Forest | 0.9176 | 0.9169 | 0.9872 | 0.9387 |
| Random Forest (Weighted) | 0.9106 | 0.9095 | 0.9870 | 0.9378 |
| Support Vector Machine | 0.8866 | 0.8863 | 0.9850 | 0.9252 |
| K-Nearest Neighbors | 0.8959 | 0.8972 | 0.9805 | 0.9222 |
| Logistic Regression | 0.8531 | 0.8487 | 0.9769 | 0.8831 |
| Naive Bayes (Gaussian) | 0.7910 | 0.8025 | 0.9591 | 0.8115 |
| Decision Tree | 0.8493 | 0.8518 | 0.9039 | 0.7370 |
| Dummy Classifier (Prior) | 0.2300 | 0.0860 | 0.5000 | 0.1667 |
| Dummy Classifier (Uniform)| 0.1500 | 0.1562 | 0.5000 | 0.1667 |

---

## **Conclusion and Recommendations**

For this land cover classification task, the **XGBoost classifier** is the most highly recommended model.

This recommendation is justified by the following:
1.  **Superior Performance**: It achieved the highest or near-highest scores across all four evaluation metrics, demonstrating its state-of-the-art predictive capability.
2.  **Robustness Across Thresholds**: Its exceptional Macro-AUC and Macro-AP scores show that it is the most reliable model across all possible decision thresholds, offering the best balance between precision and recall.
3.  **Industry Standard**: As a powerful and efficient algorithm, XGBoost is a trusted choice for complex classification problems, and its performance in this analysis confirms its suitability.

While RandomForest is a very strong alternative, XGBoost's slight performance edge makes it the definitive choice for this problem.