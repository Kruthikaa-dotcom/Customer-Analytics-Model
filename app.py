import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ── Reason + Recommendation Function ──
def generate_reason_recommendation(input_dict):
    reasons = []
    recommendations = []

    if input_dict["Age"] > 50:
        reasons.append("Customer is older → may shift to competitors")
        recommendations.append("Offer senior citizen benefits")

    if input_dict["Balance"] > 100000:
        reasons.append("High balance → may expect better services")
        recommendations.append("Provide premium banking offers")

    if input_dict["NumOfProducts"] <= 1:
        reasons.append("Low engagement with bank products")
        recommendations.append("Cross-sell more products")

    if input_dict["IsActiveMember"] == 0:
        reasons.append("Inactive customer")
        recommendations.append("Send engagement campaigns")

    if input_dict["CreditScore"] < 500:
        reasons.append("Low credit score")
        recommendations.append("Provide financial guidance")

    if input_dict["EstimatedSalary"] < 40000:
        reasons.append("Low income level")
        recommendations.append("Offer low-cost banking plans")

    if len(reasons) == 0:
        reasons.append("Stable customer behavior")
        recommendations.append("Maintain loyalty programs")

    return reasons, recommendations


# ── Page setup ──
st.set_page_config(page_title="Churn Prediction", layout="wide")
st.title("🏦 Customer Churn Prediction System")

FEATURES = [
    "CreditScore", "Age", "Balance",
    "NumOfProducts", "IsActiveMember", "EstimatedSalary"
]

# ── Session State ──
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "trained" not in st.session_state:
    st.session_state.trained = False


# ============================
# TRAIN MODEL
# ============================
st.header("1️⃣ Train Model")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.write("Preview", df.head())

    # Clean data
    df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1, errors="ignore")
    df = pd.get_dummies(df, drop_first=True)

    X = df[FEATURES]
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)

    st.session_state.model = model
    st.session_state.scaler = scaler
    st.session_state.trained = True

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    st.success(f"Model Accuracy: {acc:.2%}")


# ============================
# PREDICT CUSTOMER
# ============================
st.header("2️⃣ Predict Customer")

if st.session_state.trained:

    col1, col2, col3 = st.columns(3)

    credit = col1.number_input("Credit Score", 300, 900, 650)
    age = col2.number_input("Age", 18, 100, 40)
    balance = col3.number_input("Balance", 0.0, 200000.0, 60000.0)
    products = col1.selectbox("Products", [1, 2, 3, 4])
    active = col2.selectbox("Active Member", [1, 0])
    salary = col3.number_input("Salary", 0.0, 200000.0, 50000.0)

    if st.button("Predict"):

        data = np.array([[credit, age, balance, products, active, salary]])
        scaled = st.session_state.scaler.transform(data)

        pred = st.session_state.model.predict(scaled)[0]
        prob = st.session_state.model.predict_proba(scaled)[0][1]

        # Prediction result
        if pred == 1:
            st.error(f"⚠️ Customer will CHURN (Risk: {prob:.2%})")
        else:
            st.success(f"✅ Customer will STAY (Risk: {prob:.2%})")

        # Input dictionary
        input_dict = {
            "CreditScore": credit,
            "Age": age,
            "Balance": balance,
            "NumOfProducts": products,
            "IsActiveMember": active,
            "EstimatedSalary": salary
        }

        # Reasons + Recommendations
        reasons, recommendations = generate_reason_recommendation(input_dict)

        st.subheader("📌 Reasons for Prediction")
        for r in reasons:
            st.write("•", r)

        st.subheader("💡 Recommendations")
        for rec in recommendations:
            st.write("•", rec)

else:
    st.warning("Upload dataset first to train model")