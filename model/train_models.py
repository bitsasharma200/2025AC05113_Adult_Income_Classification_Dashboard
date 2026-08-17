"""
ML Assignment 2 - Model Training Script
Dataset: Adult Income (Census) — UCI ML Repository
Source: https://archive.ics.uci.edu/ml/datasets/adult
Student ID: 2025ac05113
"""

import pandas as pd
import numpy as np
import joblib
import os
import urllib.request
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)

# ── 1. Column definitions ────────────────────────────────────────────────────
ALL_COLUMNS = [
    'age', 'workclass', 'fnlwgt', 'education', 'education_num',
    'marital_status', 'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country',
    'income'
]
# Drop 'education' — redundant with ordinal 'education_num'
FEATURE_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education_num', 'marital_status',
    'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country'
]
NUMERIC_FEATURES     = ['age', 'fnlwgt', 'education_num', 'capital_gain',
                         'capital_loss', 'hours_per_week']
CATEGORICAL_FEATURES = ['workclass', 'marital_status', 'occupation',
                         'relationship', 'race', 'sex', 'native_country']

# ── 2. Download data ─────────────────────────────────────────────────────────
DIR = os.path.dirname(__file__)
TRAIN_FILE = os.path.join(DIR, "adult.data")
TEST_FILE  = os.path.join(DIR, "adult.test")
BASE_URL   = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"

for fname, url in [(TRAIN_FILE, f"{BASE_URL}/adult.data"),
                   (TEST_FILE,  f"{BASE_URL}/adult.test")]:
    if not os.path.exists(fname):
        print(f"Downloading {os.path.basename(fname)}…")
        urllib.request.urlretrieve(url, fname)

# ── 3. Load & combine ────────────────────────────────────────────────────────
def load_split(path, skip_header=False):
    df = pd.read_csv(path, header=None, names=ALL_COLUMNS,
                     na_values=' ?', skipinitialspace=True,
                     skiprows=1 if skip_header else 0)
    df['income'] = df['income'].astype(str).str.strip().str.rstrip('.')
    return df

train_df = load_split(TRAIN_FILE)
test_df  = load_split(TEST_FILE, skip_header=True)
raw = pd.concat([train_df, test_df], ignore_index=True)

print(f"Dataset: Adult Income (Census) — UCI ML Repository")
print(f"Combined shape: {raw.shape}  |  Missing values: {raw.isnull().sum().sum()}")

X = raw[FEATURE_NAMES].copy()
y = (raw['income'] == '>50K').astype(int).rename('target')
print(f"Features: {X.shape[1]}  |  Instances: {X.shape[0]}")
print(f"Class distribution — <=50K (0): {(y==0).sum()}  |  >50K (1): {(y==1).sum()}")

# ── 4. Impute missing values ─────────────────────────────────────────────────
for col in CATEGORICAL_FEATURES:
    X[col] = X[col].fillna(X[col].mode()[0])
for col in NUMERIC_FEATURES:
    X[col] = X[col].fillna(X[col].median())

# ── 5. Label-encode categoricals ─────────────────────────────────────────────
label_encoders = {}
for col in CATEGORICAL_FEATURES:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

# ── 6. Train / Test Split  (75 / 25) ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=11, stratify=y
)

# ── 7. Scale ─────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

joblib.dump({
    'label_encoders':      label_encoders,
    'scaler':              scaler,
    'feature_names':       FEATURE_NAMES,
    'numeric_features':    NUMERIC_FEATURES,
    'categorical_features': CATEGORICAL_FEATURES,
}, os.path.join(DIR, "preprocessor.joblib"))

# ── 8. Save test_data.csv (scaled, with target) ───────────────────────────────
out_df = pd.DataFrame(X_test_sc, columns=FEATURE_NAMES)
out_df['target'] = y_test.values
out_csv = os.path.join(DIR, '..', 'test_data.csv')
out_df.to_csv(out_csv, index=False)
print(f"\ntest_data.csv saved → {os.path.abspath(out_csv)}")

# ── 9. Define Models with tuned hyperparameters ───────────────────────────────
models = {
    "logistic_regression": LogisticRegression(
        C=1.0, solver='lbfgs', max_iter=300, random_state=11
    ),
    "decision_tree": DecisionTreeClassifier(
        max_depth=7, min_samples_split=50, criterion='gini', random_state=11
    ),
    "knn": KNeighborsClassifier(
        n_neighbors=15, weights='distance', metric='euclidean'
    ),
    "naive_bayes": GaussianNB(var_smoothing=1e-9),
    "random_forest": RandomForestClassifier(
        n_estimators=150, max_depth=10, min_samples_leaf=5,
        max_features='sqrt', random_state=11, n_jobs=-1
    ),
}

# ── 10. Train, Evaluate, Save ─────────────────────────────────────────────────
print("\n{:<25} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
    "Model", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"))
print("-" * 90)

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]

    met = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "AUC":       roc_auc_score(y_test, y_prob),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1":        f1_score(y_test, y_pred, zero_division=0),
        "MCC":       matthews_corrcoef(y_test, y_pred),
    }
    joblib.dump(model, os.path.join(DIR, f"{name}.joblib"))
    print("{:<25} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
        name, *met.values()))

print("\n✅  All models trained and saved to model/")
print("✅  test_data.csv saved to project root")
