# Adult Income Classification Dashboard — UCI Census Dataset
**BITS M.Tech AIML/DSE | Machine Learning Assignment 2 | Student ID: 2025ac05113**

---

## a. Problem Statement

Build and evaluate multiple supervised machine-learning classification models to predict whether an individual's annual income **exceeds $50,000** based on 13 census attributes from the Adult Income (Census) dataset (UCI ML Repository). Deploy an interactive Streamlit web application that allows uploading test data, selecting models, viewing evaluation metrics, ROC curves, feature importance, and performing live individual income risk assessment.

---

## b. Dataset Description

| Attribute | Details |
|-----------|---------|
| **Name** | Adult Income (Census) |
| **Source** | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/adult) |
| **Instances** | 48,842 |
| **Features** | 13 census attributes (age, workclass, fnlwgt, education level, marital status, occupation, relationship, race, sex, capital gain, capital loss, hours per week, native country) |
| **Target** | Binary — 0 = Annual Income ≤ $50K,  1 = Annual Income > $50K |
| **Missing values** | `?` replaced with column mode for categorical features |

**Pre-processing pipeline:** Mode imputation → Label Encoding → 'StandardScaler' 
**Train/Test split:** 75 % training (36,631 samples) / 25 % test (12,211 samples), stratified, random_state=11

---

## c. GitHub Repository Link

> 🔗 **https://github.com/bitsasharma200/2025AC05113_Adult_Income_Classification_Dashboard
**

Repository structure:
```

2025AC05113_Adult_Income_Classification_Dashboard/
├── app.py                      ← Streamlit application
├── requirements.txt
├── README.md
├── test_data.csv               ← Pre-processed test data (12,211 rows × 14 cols incl. target)
└── model/
    ├── train_models.py         ← Training script
    ├── adult.data              ← Raw UCI training data
    ├── adult.test              ← Raw UCI test data
    ├── preprocessor.joblib     ← Label encoders + StandardScaler
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    └── random_forest.joblib
```

---

## d. Models Used & Evaluation Metrics

### Model Hyperparameters

| Model | Key Hyperparameters |
|-------|---------------------|
| Logistic Regression | `C=1.0`, `solver=lbfgs`, `max_iter=300`, `random_state=11` |
| Decision Tree | `criterion=gini`, `max_depth=7`, `min_samples_split=50`, `random_state=11` |
| K-Nearest Neighbour | `n_neighbors=15`, `weights=distance`, `metric=euclidean` |
| Naive Bayes | `var_smoothing=1e-9` |
| Random Forest | `n_estimators=150`, `max_depth=10`, `min_samples_leaf=5`, `max_features=sqrt`, `random_state=11` |

### Comparison Table

> All metrics computed on the held-out test set (12,211 samples, stratified split, `random_state=11`).

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8228 | 0.8468 | 0.6988 | 0.4559 | 0.5518 | 0.4632 |
| Decision Tree (Gini, depth=7) | 0.8532 | 0.8978 | 0.7808 | 0.5376 | 0.6368 | 0.5637 |
| K-Nearest Neighbour (k=15, distance-weighted) | 0.8313 | 0.8792 | 0.6752 | 0.5684 | 0.6172 | 0.5132 |
| Naive Bayes (Gaussian) | 0.7996 | 0.8478 | 0.6703 | 0.3200 | 0.4332 | 0.3628 |
| **Random Forest (150 trees, depth=10)** | **0.8564** | **0.9142** | **0.7954** | **0.5387** | **0.6423** | **0.5732** |

> 🟢 **Bold** = best per metric across all models.

---

### Observations on Model Performance

| ML Model Name | Observation |
|---|---|
| Logistic Regression | Achieves 82.28% accuracy and AUC of 0.8468, but has the **lowest Recall (45.59%)** among all models. With `C=1.0` (light regularisation) and only 300 iterations, the linear decision boundary struggles to capture the non-linear interactions between categorical income predictors (occupation, marital status). It heavily favours the majority class (≤$50K), missing nearly half of the high-income individuals. |
| Decision Tree (Gini, depth=7) | Strong performer with 85.32% accuracy and AUC 0.8978. Limiting `max_depth=7` with `min_samples_split=50` effectively controls overfitting on this 48K-sample dataset. Precision (78.08%) is substantially better than Logistic Regression, reflecting that the tree can separate the high-income class more cleanly using threshold-based splits on capital gain and education level. |
| K-Nearest Neighbour (k=15, distance-weighted) | Mid-tier accuracy (83.13%) but best **Recall (56.84%)** — distance-weighted voting with `k=15` neighbours captures more high-income cases at the cost of slightly lower Precision (67.52%). Performance is sensitive to the high dimensionality of the scaled feature space; AUC of 0.8792 confirms reasonable probability ranking. |
| Naive Bayes (Gaussian) | **Weakest model overall** — accuracy 79.96%, the lowest Recall (32.00%), and lowest F1 (0.4332). The Gaussian independence assumption is poorly suited to strongly correlated census features (e.g., marital status and relationship, or education and occupation). It systematically under-predicts the >$50K class. Useful only as a fast probabilistic baseline. |
| Random Forest (150 trees, depth=10) | 🏆 **Best overall performer.** Highest Accuracy (85.64%), AUC (**0.9142**), Precision (79.54%), F1 Score (0.6423), and MCC (0.5732). Ensemble averaging over 150 trees with `max_depth=10` and `min_samples_leaf=5` yields the best bias-variance trade-off. Feature importance highlights **capital_gain**, **education_num**, and **hours_per_week** as the strongest predictors of high income. |
| **Overall Winner** | 🏆 **Random Forest** — best on 5 of 6 metrics (Accuracy, AUC, Precision, F1, MCC). KNN leads only on Recall. Random Forest provides the most reliable and balanced predictions for income classification on this dataset. |

---

## Unique App Features

1. **ROC Curve Comparison** — all 5 models overlaid on a single plot
2. **Random Forest Feature Importance** — horizontal bar chart with gradient colour
3. **Interactive Income Predictor** — sliders + dropdowns for 13 census features with live income probability and progress bar

---

## How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/bitsasharma200/2025AC05113_Adult_Income_Classification_Dashboard.git
cd 2025AC05113_Adult_Income_Classification_Dashboard

# 2. Install dependencies
pip3 install -r requirements.txt

# 3. Train models (downloads data, generates model/*.joblib and test_data.csv)
python3 model/train_models.py

# 4. Launch Streamlit app
streamlit run app.py
```

Then open http://localhost:8501 and upload `test_data.csv`.

---

## Deploying on Streamlit Community Cloud

1. Push this repo to GitHub
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud) → Sign in with GitHub
3. Click **New App** → Select repo → Branch: `main` → Main file: `app.py`
4. Click **Deploy** — live in ~2 minutes
