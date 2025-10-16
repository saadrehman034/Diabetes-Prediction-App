import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Diabetes Predictor", page_icon="🩸", layout="wide")
st.title("🩺 Diabetes Prediction App")
st.write("Predict whether a patient is diabetic using an optimized **XGBoost Model** (with auto-tuning).")

# 📊 LOAD DATA
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)

# Replace zeros in physiological features
for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    df[col] = df[col].replace(0, np.nan)
    df[col].fillna(df[col].median(), inplace=True)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split first (SMOTE only on train set)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE only on train set
from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
X_train_res, y_train_res = rus.fit_resample(X_train_scaled, y_train)

# ⚙️ MODEL + GRID SEARCH
st.subheader("⚙️ Model Training and Optimization")

xgb = XGBClassifier(
    eval_metric="logloss",
    random_state=42
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.05, 0.1],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring="accuracy",
    n_jobs=-1,
    cv=cv,
    verbose=0
)

with st.spinner("⏳ Training and optimizing model (this may take a moment)..."):
    grid_search.fit(X_train_res, y_train_res)

best_model = grid_search.best_estimator_
best_params = grid_search.best_params_

st.success("✅ Model training complete!")
st.write("**Best Parameters Found:**")
st.json(best_params)

# 📈 EVALUATION
y_pred = best_model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

st.subheader("📈 Model Performance")
st.success(f"🏆 Accuracy: {acc * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.text("🧾 Classification Report:")
st.text(classification_report(y_test, y_pred))

# 🧍‍♂️  SIDEBAR INPUT
st.sidebar.header("🔍 Input Patient Features")

user_input = {}
user_input["Pregnancies"] = st.sidebar.slider("Pregnancies", 0, 17, 2)
user_input["Glucose"] = st.sidebar.slider("Glucose", 50, 200, 120)
user_input["BloodPressure"] = st.sidebar.slider("Blood Pressure", 40, 122, 70)
user_input["SkinThickness"] = st.sidebar.slider("Skin Thickness", 0, 100, 20)
user_input["Insulin"] = st.sidebar.slider("Insulin", 0, 846, 79)
user_input["BMI"] = st.sidebar.slider("BMI", 15.0, 50.0, 25.0)
user_input["DiabetesPedigreeFunction"] = st.sidebar.slider("Diabetes Pedigree Function", 0.05, 2.5, 0.5)
user_input["Age"] = st.sidebar.slider("Age", 20, 80, 35)

if st.sidebar.button("🩸 Predict Diabetes"):
    input_df = pd.DataFrame([user_input])
    input_scaled = scaler.transform(input_df)
    prediction = best_model.predict(input_scaled)[0]

    st.sidebar.markdown("---")
    if prediction == 1:
        st.sidebar.error("⚠️ The model predicts: **Diabetic**")
    else:
        st.sidebar.success("✅ The model predicts: **Non-Diabetic**")

# 🧠 FOOTER
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & XGBoost (Auto-tuned)")
