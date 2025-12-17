import streamlit as st
import numpy as np
import pickle

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------
# Load Model + Scaler
# ---------------------------------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ---------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------
st.markdown("""
<style>

/* Make all input boxes have white border */
div[data-baseweb="input"] input {
    border: 2px solid white !important;
    color: white !important;           /* Input text color white */
}

div[data-baseweb="input"] {
    border-radius: 8px !important;
}

/* For number input containers */
.css-1n543e5, .css-1inwz65, .stNumberInput input {
    color: white !important;
    border: 2px solid white !important;
}

/* Label text for inputs */
label p {
    color: white !important;
    font-weight: 500;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------
st.sidebar.title("🩺 Diabetes Predictor")
page = st.sidebar.radio("Navigation", ["Home", "Predict", "About"])

# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------
if page == "Home":

    home_html = """
    <h2>🏠 Welcome to the Diabetes Prediction System</h2>

    <div class='card'>
        <h4>✨ What This Tool Does</h4>
        <p>This medical tool predicts whether a person is at <b>high risk of diabetes</b> based on important health parameters such as glucose level, BMI, blood pressure, insulin levels, and more.</p>
    </div>

    <div class='card'>
        <h4>🔹 Why Use This Tool?</h4>
        <ul>
            <li>Instant diabetes risk estimation</li>
            <li>Simple and professional medical interface</li>
            <li>Accurate model trained on real clinical dataset</li>
            <li>PDF report generation option</li>
        </ul>
    </div>

    <div class='card'>
        <h4>🧭 Navigation Guide</h4>
        <ul>
            <li><b>Predict:</b> Enter health readings to check diabetes risk</li>
            <li><b>About:</b> Learn how each parameter influences diabetes</li>
        </ul>
    </div>
    """

    st.markdown(home_html, unsafe_allow_html=True)

# ---------------------------------------------------
# PREDICTION PAGE
# ---------------------------------------------------
elif page == "Predict":

    st.title("🩺 Diabetes Risk Prediction")

    st.write("Enter patient health details below:")

    # Sidebar inputs
    Pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    Glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
    BloodPressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    SkinThickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    Insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=79)
    BMI = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
    DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
    Age = st.number_input("Age", min_value=1, max_value=120, value=30)

    input_data = np.array([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                            Insulin, BMI, DiabetesPedigreeFunction, Age]])

    if st.button("Predict Diabetes"):
        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)

        st.write("---")

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Diabetes Detected!")
        else:
            st.success("✅ No Diabetes Detected.")

# ---------------------------------------------------
# ABOUT PAGE
# ---------------------------------------------------
elif page == "About":

    about_html = """
    <h2>ℹ️ About the Diabetes Prediction System</h2>

    <div class='card'>
        <h4>🔍 What This System Does</h4>
        <p>
        This system estimates diabetes risk using clinical health indicators. 
        It analyzes multiple medical parameters and provides an easy interpretation 
        to help understand a patient's potential diabetes risk.
        </p>
    </div>

    <div class='card'>
        <h4>📊 Key Medical Indicators Used</h4>
        <ul>
            <li><b>Glucose Level:</b> The strongest indicator of diabetes.</li>
            <li><b>BMI:</b> Higher BMI increases insulin resistance risk.</li>
            <li><b>Insulin Levels:</b> Low or high insulin levels may indicate metabolic issues.</li>
            <li><b>Blood Pressure:</b> Important for cardiovascular and diabetes complications.</li>
            <li><b>Age:</b> Diabetes risk increases after age 30.</li>
            <li><b>Pregnancies:</b> More pregnancies increase gestational diabetes chances.</li>
        </ul>
    </div>

    <div class='card'>
        <h4>📌 Disclaimer</h4>
        <p>This tool is for awareness and educational purposes only. It does not replace professional medical diagnosis.</p>
    </div>
    """

    st.markdown(about_html, unsafe_allow_html=True)
