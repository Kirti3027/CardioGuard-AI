import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="CardioGuard AI", layout="wide")

# Clean medical background with translucent white readability overlay
BG_IMAGE_URL = "https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=1920&q=80"

st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(255, 255, 255, 0.88), rgba(255, 255, 255, 0.92)), url("{BG_IMAGE_URL}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_trained_model():
    df = pd.read_csv("heart.csv")
    X = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"]
    num_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
    cat_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    pipe.fit(X_train, y_train)
    return pipe

model = load_trained_model()
metrics_df = pd.read_csv("model_comparison.csv")
feat_df = pd.read_csv("feature_importance.csv")
fairness_df = pd.read_csv("fairness_audit.csv")

st.title("CardioGuard AI: Supervised ML Cardiovascular Risk Predictor")
st.caption("Built on Coursera 'Machine Learning for All' Principles: Supervised Learning, Data Features, Evaluation & AI Ethics")

tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 1. Live Prediction (Module 1)",
    "📊 2. Model Evaluation (Module 3)",
    "🧬 3. Data Features (Module 2)",
    "⚖️ 4. AI Ethics & Bias Audit (Module 4)"
])

with tab1:
    st.subheader("Enter Patient Clinical Features")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", 18, 100, 52)
        sex = st.selectbox("Sex", ["M", "F"])
        cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
        rbp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 130)
    with c2:
        chol = st.number_input("Serum Cholesterol (mg/dl)", 0, 600, 220)
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
        ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
    with c3:
        angina = st.selectbox("Exercise-Induced Angina", ["N", "Y"])
        oldpeak = st.number_input("ST Depression (Oldpeak)", -3.0, 7.0, 1.0, step=0.1)
        slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    if st.button("Predict Cardiovascular Risk", type="primary"):
        row = pd.DataFrame([{
            "Age": age, "Sex": sex, "ChestPainType": cp, "RestingBP": rbp,
            "Cholesterol": chol, "FastingBS": fbs, "RestingECG": ecg,
            "MaxHR": max_hr, "ExerciseAngina": angina, "Oldpeak": oldpeak,
            "ST_Slope": slope
        }])
        pred = model.predict(row)[0]
        prob = model.predict_proba(row)[0][1] * 100
        st.divider()
        if pred == 1:
            st.error(f"⚠️ **High Cardiovascular Risk Detected** — Estimated Probability: **{prob:.1f}%**")
        else:
            st.success(f"✅ **Low Cardiovascular Risk Detected** — Estimated Probability: **{prob:.1f}%**")

with tab2:
    st.subheader("Supervised Classifier Comparison (80/20 Train-Test Split)")
    st.dataframe(metrics_df, use_container_width=True)
    st.bar_chart(metrics_df.set_index("Model")["Accuracy (%)"])

with tab3:
    st.subheader("Top 10 Most Influential Clinical Features")
    st.bar_chart(feat_df.set_index("Feature")["Importance"])

with tab4:
    st.subheader("Demographic Fairness & Responsible AI Audit")
    st.dataframe(fairness_df, use_container_width=True)
    st.info("**Ethical AI Disclaimer:** This tool is an academic decision-support prototype and must not replace diagnosis by a qualified cardiologist.")
