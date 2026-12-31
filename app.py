import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "titanic.csv"

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="wide")
st.title("🚢 Titanic Survival Predictor")
st.caption("A beginner-friendly machine learning project built with Scikit-learn and Streamlit.")

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    try:
        df = pd.read_csv(DATA_URL)
        DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        return df
    except Exception:
        return None

def build_pipeline():
    numeric_features = ["age", "sibsp", "parch", "fare"]
    categorical_features = ["sex", "class", "embarked", "alone"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    return Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", LogisticRegression(max_iter=1000, random_state=42)),
    ])

@st.cache_resource
def train_model(data):
    features = ["age", "sibsp", "parch", "fare", "sex", "class", "embarked", "alone"]
    df = data[features + ["survived"]].copy()
    X, y = df[features], df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")

    parameter_grid = {
        "model__C": [0.1, 1.0, 10.0],
        "model__solver": ["liblinear", "lbfgs"],
    }
    search = GridSearchCV(pipeline, parameter_grid, cv=5, scoring="accuracy", n_jobs=-1)
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "best_params": search.best_params_,
        "confusion": confusion_matrix(y_test, predictions),
    }
    return best_model, metrics

with st.sidebar:
    st.header("Project information")
    st.write("**Model:** Logistic Regression")
    st.write("**Preprocessing:** Imputation, encoding and scaling")
    st.write("**Validation:** 5-fold cross-validation")
    st.write("**Tuning:** GridSearchCV")
    st.write("**Test split:** 80% train / 20% test")
    st.divider()
    st.caption("Educational demonstration. Predictions are estimates, not historical certainty.")

data = load_data()
if data is None:
    st.error("Could not download the Titanic dataset. Check your internet connection.")
    uploaded = st.file_uploader("Upload a compatible Titanic CSV", type=["csv"])
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    else:
        st.stop()

required_columns = {
    "survived", "pclass", "sex", "age", "sibsp", "parch",
    "fare", "embarked", "class", "alone"
}
missing = required_columns - set(data.columns)
if missing:
    st.error(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    st.stop()

data = data.copy()
data["alone"] = data["alone"].astype("object")
data["survived"] = pd.to_numeric(data["survived"], errors="coerce")
data = data.dropna(subset=["survived"])
data["survived"] = data["survived"].astype(int)

st.success(f"Dataset loaded: {len(data):,} passenger records.")
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview", "📊 Explore data", "🧠 Model results", "🔮 Make a prediction"
])

with tab1:
    st.subheader("Project overview")
    a, b, c = st.columns(3)
    a.metric("Passengers", f"{len(data):,}")
    b.metric("Survival rate", f"{data['survived'].mean() * 100:.1f}%")
    c.metric("Features used", "8")
    st.markdown("""
    **Goal:** Predict whether a passenger survived the Titanic disaster.

    **How it works:**
    1. Fill missing values.
    2. Encode categorical data and scale numerical data.
    3. Train Logistic Regression inside a Scikit-learn Pipeline.
    4. Use cross-validation and GridSearchCV.
    5. Evaluate on a separate, held-out test set.
    """)
    st.info("Features include age, gender, passenger class, fare, family counts, embarkation port and travelling-alone status.")

with tab2:
    st.subheader("Explore the dataset")
    st.dataframe(data.head(15), use_container_width=True)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots()
        sns.countplot(data=data, x="survived", ax=ax)
        ax.set_xticklabels(["Did not survive", "Survived"])
        ax.set_title("Survival counts")
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Passengers")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots()
        sns.countplot(data=data, x="sex", hue="survived", ax=ax)
        ax.set_title("Survival by gender")
        ax.set_xlabel("Gender")
        ax.set_ylabel("Passengers")
        st.pyplot(fig)
        plt.close(fig)

with tab3:
    st.subheader("Train and evaluate the model")
    if st.button("Train model and show results", type="primary"):
        with st.spinner("Training, cross-validating and tuning the model..."):
            model, metrics = train_model(data)
            st.session_state["trained_model"] = model
            st.session_state["metrics"] = metrics
        st.success("Training and evaluation complete!")

    if "metrics" in st.session_state:
        metrics = st.session_state["metrics"]
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Test accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        x2.metric("Precision", f"{metrics['precision']:.3f}")
        x3.metric("Recall", f"{metrics['recall']:.3f}")
        x4.metric("F1-score", f"{metrics['f1']:.3f}")
        st.write(f"**5-fold CV accuracy:** {metrics['cv_mean'] * 100:.1f}% ± {metrics['cv_std'] * 100:.1f}%")
        st.write("**Best hyperparameters:**")
        st.json(metrics["best_params"])
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay(
            metrics["confusion"],
            display_labels=["Did not survive", "Survived"]
        ).plot(ax=ax, colorbar=False)
        ax.set_title("Confusion matrix (test set)")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Cross-validation and hyperparameter search use training data only. Final metrics use the held-out test set.")
    else:
        st.info("Click **Train model and show results** to run the complete ML workflow.")

with tab4:
    st.subheader("Try a passenger profile")
    col1, col2 = st.columns(2)
    with col1:
        passenger_class = st.selectbox("Ticket class", ["First", "Second", "Third"], index=2)
        sex = st.selectbox("Gender", ["female", "male"])
        age = st.slider("Age", 1, 80, 25)
        fare = st.number_input("Ticket fare", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with col2:
        sibsp = st.number_input("Siblings / spouses aboard", min_value=0, max_value=8, value=0)
        parch = st.number_input("Parents / children aboard", min_value=0, max_value=6, value=0)
        embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"])
        alone = st.selectbox("Travelling alone?", [True, False])

    if st.button("Predict survival", type="primary"):
        if "trained_model" not in st.session_state:
            st.warning("Please train the model first in the Model results tab.")
        else:
            passenger = pd.DataFrame([{
                "age": age, "sibsp": sibsp, "parch": parch, "fare": fare,
                "sex": sex, "class": passenger_class, "embarked": embarked,
                "alone": alone,
            }])
            prediction = st.session_state["trained_model"].predict(passenger)[0]
            probability = st.session_state["trained_model"].predict_proba(passenger)[0][1]
            if prediction == 1:
                st.success(f"Prediction: Likely to survive ({probability * 100:.1f}% model-estimated probability)")
            else:
                st.error(f"Prediction: Likely not to survive ({(1 - probability) * 100:.1f}% model-estimated probability)")
            st.caption("This is a model estimate based on dataset patterns, not a guarantee.")

st.divider()
st.caption("Titanic Survival Prediction | Scikit-learn ML Pipeline | Educational project")
