from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="💰", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "insurance_cost_prediction_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <style>
        .block-container { max-width: 1180px; padding-top: 2rem; }
        .hero {
            padding: 2rem; border-radius: 18px; color: white;
            background: linear-gradient(120deg, #102a43, #176b87);
            margin-bottom: 1.5rem;
        }
        .hero h1 { color: white; margin-bottom: .4rem; }
        .hero p { color: #d9eaf2; margin-bottom: 0; }
        div.stFormSubmitButton > button {
            width: 100%; min-height: 2.8rem; border-radius: 10px;
            font-weight: 650;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("💰 Insurance AI")
    st.caption("Medical Insurance Cost Prediction")
    st.divider()
    st.subheader("Model information")
    st.write("**Algorithm:** Gradient Boosting Regressor")
    st.write("**Test R²:** 0.8982")
    st.write("**MAE:** 2,574.88")
    st.write("**RMSE:** 4,324.34")
    st.divider()
    st.caption("Educational portfolio project")

st.markdown(
    """
    <div class="hero">
        <h1>Insurance Cost Prediction</h1>
        <p>Estimate medical insurance charges from customer attributes using machine learning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Put insurance_cost_prediction_model.joblib in the same folder as app.py.")
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error("Could not load the model: " + str(exc))
    st.info("Check compatibility between the installed scikit-learn version and the training environment.")
    st.stop()

st.subheader("Customer information")
st.write("Enter customer details and generate an estimated charge.")

with st.form("customer_information"):
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input("Age", 18, 100, 35)
        sex = st.selectbox("Sex", ["female", "male"])
    with col2:
        bmi = st.number_input("BMI", 10.0, 70.0, 28.5, step=0.1)
        children = st.number_input("Number of children", 0, 10, 2)
    with col3:
        smoker = st.selectbox("Smoking status", ["no", "yes"])
        region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])
    submitted = st.form_submit_button("Generate prediction")

if submitted:
    customer = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region": [region],
    })
    try:
        prediction = float(model.predict(customer)[0])
        st.divider()
        st.subheader("Prediction result")
        result_col, details_col = st.columns([1, 1])
        with result_col:
            st.metric("Estimated insurance charges", "USD {:,.2f}".format(prediction))
        with details_col:
            st.write("**Customer profile**")
            st.dataframe(customer, use_container_width=True, hide_index=True)
        st.caption("This is a machine learning estimate, not an actual insurance quotation.")
    except Exception as exc:
        st.error("Prediction failed: " + str(exc))
else:
    st.info("Complete the form and click Generate prediction.")

st.divider()
st.caption("Built with Python, Pandas, Scikit-learn and Streamlit.")
