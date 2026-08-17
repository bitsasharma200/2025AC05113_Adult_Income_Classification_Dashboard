"""
ML Assignment 2 — Adult Income Classification Dashboard
BITS M.Tech AIML/DSE | Student ID: 2025ac05113
Dataset: Adult Income (Census) — UCI ML Repository
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report, roc_curve,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Adult Income Classifier",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    div[data-testid="stMetricValue"] { font-size: 1.6rem !important; color: #1a6b2e; }
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💰 Adult Income Classification Dashboard")
st.markdown("**Adult Income (Census) Dataset — UCI ML Repository**")
st.markdown("*BITS M.Tech AIML/DSE — Machine Learning Assignment 2 | Student: 2025ac05113*")
st.divider()

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    'age', 'workclass', 'fnlwgt', 'education_num', 'marital_status',
    'occupation', 'relationship', 'race', 'sex',
    'capital_gain', 'capital_loss', 'hours_per_week', 'native_country'
]

FEATURE_LABELS = {
    'age':            'Age (years)',
    'workclass':      'Employment Type',
    'fnlwgt':         'Census Weight (fnlwgt)',
    'education_num':  'Education Level (1–16)',
    'marital_status': 'Marital Status',
    'occupation':     'Occupation',
    'relationship':   'Relationship',
    'race':           'Race',
    'sex':            'Sex',
    'capital_gain':   'Capital Gain ($)',
    'capital_loss':   'Capital Loss ($)',
    'hours_per_week': 'Hours Worked per Week',
    'native_country': 'Native Country',
}

WORKCLASS_OPTS    = ['Private', 'Self-emp-not-inc', 'Self-emp-inc',
                     'Federal-gov', 'Local-gov', 'State-gov', 'Without-pay']
MARITAL_OPTS      = ['Married-civ-spouse', 'Divorced', 'Never-married',
                     'Separated', 'Widowed', 'Married-spouse-absent']
OCCUPATION_OPTS   = ['Tech-support', 'Craft-repair', 'Other-service', 'Sales',
                     'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners',
                     'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing',
                     'Transport-moving', 'Priv-house-serv', 'Protective-serv']
RELATIONSHIP_OPTS = ['Husband', 'Not-in-family', 'Wife', 'Own-child',
                     'Unmarried', 'Other-relative']
RACE_OPTS         = ['White', 'Black', 'Asian-Pac-Islander',
                     'Amer-Indian-Eskimo', 'Other']
COUNTRY_OPTS      = ['United-States', 'Mexico', 'Philippines', 'Germany',
                     'Canada', 'India', 'England', 'Cuba', 'Japan', 'Other']

MODEL_KEYS = [
    "logistic_regression", "decision_tree", "knn",
    "naive_bayes", "random_forest",
]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree":       "Decision Tree (Gini, depth=7)",
    "knn":                 "K-Nearest Neighbour (k=15, distance-weighted)",
    "naive_bayes":         "Naive Bayes (Gaussian)",
    "random_forest":       "Random Forest (150 trees, depth=10)",
}
CLASS_NAMES = ["<=50K (0)", ">50K (1)"]
PALETTE     = ["#2ecc71", "#e67e22", "#3498db", "#9b59b6", "#e74c3c"]

# ── Load artefacts ────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource(show_spinner="Loading models…")
def load_all_models():
    model_dir = os.path.join(BASE, "model")
    loaded = {}
    for key in MODEL_KEYS:
        path = os.path.join(model_dir, f"{key}.joblib")
        if os.path.exists(path):
            loaded[key] = joblib.load(path)
        else:
            st.warning(f"Model file not found: {path}")
    return loaded

@st.cache_resource(show_spinner="Loading preprocessor…")
def load_preprocessor():
    path = os.path.join(BASE, "model", "preprocessor.joblib")
    return joblib.load(path) if os.path.exists(path) else None

models       = load_all_models()
preprocessor = load_preprocessor()


def compute_metrics(model, X, y):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return {
        "Accuracy":  round(accuracy_score(y, y_pred), 4),
        "AUC":       round(roc_auc_score(y, y_prob), 4),
        "Precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y, y_pred, zero_division=0), 4),
        "MCC":       round(matthews_corrcoef(y, y_pred), 4),
    }, y_pred, y_prob


def encode_patient(raw_dict):
    """Apply saved label encoders + scaler to a raw patient dict."""
    encoders = preprocessor['label_encoders']
    scaler   = preprocessor['scaler']
    row = pd.DataFrame([raw_dict], columns=FEATURE_NAMES)
    for col, le in encoders.items():
        val = str(row[col].iloc[0])
        row[col] = le.transform([val])[0] if val in le.classes_ \
                   else le.transform([le.classes_[0]])[0]
    return scaler.transform(row[FEATURE_NAMES].astype(float))


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Test Data")
    uploaded_file = st.file_uploader("Upload test_data.csv", type=["csv"],
                                     help="Use test_data.csv from the repository.")
    st.header("🔧 Model Selection")
    selected_key = st.selectbox("Choose a model to inspect",
                                options=MODEL_KEYS,
                                format_func=lambda k: MODEL_LABELS[k])
    st.divider()
    st.markdown("**Dataset:** Adult Income (Census)")
    st.markdown("**Source:** UCI ML Repository")
    st.markdown("**Features:** 13 | **Instances:** 48,842")
    st.markdown("**Task:** Binary Classification")
    st.markdown("**Split:** 75 % train / 25 % test")


# ── Landing screen ────────────────────────────────────────────────────────────
if uploaded_file is None:
    st.info("👈 Upload **test_data.csv** from the repository using the sidebar.")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📖 About This App")
        st.markdown("""
**Dataset:** Adult Income (Census) — UCI ML Repository

**Problem:** Binary classification — predict whether an individual's
annual income exceeds **$50,000** based on 13 census attributes
including age, education, occupation, marital status, and work hours.

**Pre-processing:**
- Missing values (`?`) filled with column mode
- Categorical features label-encoded
- `StandardScaler` applied to all 13 features
- 75 / 25 stratified split (`random_state=11`)

**Models implemented:**
- Logistic Regression (`C=1.0`, `lbfgs`, `max_iter=300`)
- Decision Tree (Gini, `max_depth=7`, `min_samples_split=50`)
- K-Nearest Neighbour (`k=15`, distance-weighted, Euclidean)
- Naive Bayes (Gaussian, `var_smoothing=1e-9`)
- Random Forest (150 trees, `max_depth=10`, `min_samples_leaf=5`)
""")
    with col2:
        st.subheader("🔬 Feature Glossary")
        gdf = pd.DataFrame(
            [(k, v) for k, v in FEATURE_LABELS.items()],
            columns=["Feature", "Description"])
        st.dataframe(gdf, use_container_width=True, hide_index=True)

else:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data Preview")
    st.dataframe(df.head(6), use_container_width=True)
    st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    if "target" not in df.columns:
        st.error("❌ The CSV must contain a **'target'** column (0 = <=50K, 1 = >50K).")
        st.stop()

    X_test = df.drop("target", axis=1).values
    y_test = df["target"].values

    model = models.get(selected_key)
    if model is None:
        st.error(f"Model '{selected_key}' not loaded. Ensure model/*.joblib files exist.")
        st.stop()

    metrics, y_pred, y_prob = compute_metrics(model, X_test, y_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.subheader(f"📈 Evaluation Metrics — {MODEL_LABELS[selected_key]}")
    cols = st.columns(6)
    for col, (name, val) in zip(cols, metrics.items()):
        col.metric(name, val)

    # ── Confusion matrix + report ─────────────────────────────────────────────
    st.subheader("🔢 Confusion Matrix & Classification Report")
    left, right = st.columns([1, 1])
    with left:
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {MODEL_LABELS[selected_key]}", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.text(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    st.divider()

    # ── ROC Curves (all models) ───────────────────────────────────────────────
    st.subheader("📉 ROC Curve — All Models")
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    for key, clr in zip(MODEL_KEYS, PALETTE):
        m = models.get(key)
        if m is None:
            continue
        prob = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax_roc.plot(fpr, tpr, color=clr, lw=2,
                    label=f"{MODEL_LABELS[key]}  (AUC={auc:.4f})")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves — Adult Income Classification")
    ax_roc.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    st.pyplot(fig_roc)
    plt.close(fig_roc)

    st.divider()

    # ── All-models comparison table ───────────────────────────────────────────
    st.subheader("📊 All Models — Comparison Table")
    rows = []
    for key in MODEL_KEYS:
        m = models.get(key)
        if m is None:
            continue
        met, _, _ = compute_metrics(m, X_test, y_test)
        rows.append({"Model": MODEL_LABELS[key], **met})
    compare_df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(
        compare_df.style.highlight_max(axis=0, color="#d4f5d4")
                        .highlight_min(axis=0, color="#fff3cd"),
        use_container_width=True)
    st.caption("🟢 Green = best per metric | 🟡 Yellow = lowest per metric")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    st.subheader("📊 Metric Bar Chart — All Models")
    chart_metric = st.selectbox("Select metric to visualise",
                                options=["Accuracy", "AUC", "Precision",
                                         "Recall", "F1 Score", "MCC"])
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.bar(compare_df.index, compare_df[chart_metric],
            color=PALETTE, edgecolor="white", width=0.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel(chart_metric, fontsize=11)
    ax2.set_title(f"{chart_metric} — Adult Income Dataset", fontsize=12)
    ax2.tick_params(axis="x", rotation=18)
    ax2.axhline(compare_df[chart_metric].mean(), color="grey", linestyle="--", lw=1,
                label=f"Mean = {compare_df[chart_metric].mean():.4f}")
    ax2.legend(fontsize=9)
    for i, v in enumerate(compare_df[chart_metric]):
        ax2.text(i, v + 0.012, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # ── Feature Importance — Random Forest ────────────────────────────────────
    st.subheader("🌲 Feature Importance — Random Forest")
    rf = models.get("random_forest")
    if rf is not None:
        imp_df = pd.DataFrame({
            "Feature":    [FEATURE_LABELS[f] for f in FEATURE_NAMES],
            "Importance": rf.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(imp_df)))
        ax3.barh(imp_df["Feature"], imp_df["Importance"],
                 color=colors, edgecolor="white")
        ax3.set_xlabel("Mean Decrease in Impurity")
        ax3.set_title("Random Forest — Feature Importance\n(Adult Income Dataset)")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption("Higher bar → greater contribution to model decisions.")

    st.divider()

    # ── Individual Income Predictor ───────────────────────────────────────────
    st.subheader("🧑 Individual Income Predictor")
    st.markdown("Enter census attributes to estimate whether annual income **exceeds $50K**.")

    if preprocessor is None:
        st.warning("Preprocessor not found — individual predictor unavailable.")
    else:
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            p_age    = st.slider("Age (years)", 17, 90, 38)
            p_edu    = st.slider("Education Level (1–16)", 1, 16, 10,
                                 help="1=Preschool … 16=Doctorate")
            p_hpw    = st.slider("Hours per Week", 1, 99, 40)
            p_cgain  = st.number_input("Capital Gain ($)", 0, 100000, 0, step=500)
            p_closs  = st.number_input("Capital Loss ($)", 0, 5000, 0, step=100)
        with pc2:
            p_wc     = st.selectbox("Workclass", WORKCLASS_OPTS)
            p_ms     = st.selectbox("Marital Status", MARITAL_OPTS)
            p_occ    = st.selectbox("Occupation", OCCUPATION_OPTS)
        with pc3:
            p_rel    = st.selectbox("Relationship", RELATIONSHIP_OPTS)
            p_race   = st.selectbox("Race", RACE_OPTS)
            p_sex    = st.selectbox("Sex", ["Male", "Female"])
            p_nc     = st.selectbox("Native Country", COUNTRY_OPTS)
            p_fnlwgt = st.number_input("Census Weight (fnlwgt)", 10000, 1500000, 189664)

        raw_input = {
            'age': p_age, 'workclass': p_wc, 'fnlwgt': p_fnlwgt,
            'education_num': p_edu, 'marital_status': p_ms,
            'occupation': p_occ, 'relationship': p_rel, 'race': p_race,
            'sex': p_sex, 'capital_gain': p_cgain, 'capital_loss': p_closs,
            'hours_per_week': p_hpw, 'native_country': p_nc,
        }

        try:
            X_patient = encode_patient(raw_input)
            assess_model = models.get(selected_key)
            if assess_model:
                prob = assess_model.predict_proba(X_patient)[0, 1]
                label  = "💰 Income likely **>$50K**" if prob >= 0.5 else "📉 Income likely **≤$50K**"
                colour = "#1a6b2e" if prob >= 0.5 else "#c0392b"
                st.markdown(
                    f"<h3 style='color:{colour}; text-align:center'>"
                    f"{label} &nbsp;|&nbsp; Probability: {prob:.1%}</h3>",
                    unsafe_allow_html=True)
                st.progress(float(prob))
                st.caption(f"Model: **{MODEL_LABELS[selected_key]}**")
        except Exception as e:
            st.error(f"Prediction error: {e}")
