import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="AdaBoost Classifier",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model
# ------------------------------------------------
model = pickle.load(open("models/AdaBoost_Classifier.pkl", "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>🔬 Breast Cancer Classification App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict whether a tumor is <b>Malignant</b> or <b>Benign</b>
    using AdaBoost Classification
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header("⚙️ Model Information")
st.sidebar.success("Algorithm : AdaBoost Classifier")
st.sidebar.success("Hyperparameter Tuning : GridSearchCV")
st.sidebar.success("Dataset : Breast Cancer Wisconsin")
st.sidebar.markdown("---")
st.sidebar.markdown("###Model Performance")
st.sidebar.markdown("**Accuracy :** `96.49%`")
st.sidebar.markdown("**Best n_estimators :** `50`")
st.sidebar.markdown("**Best learning_rate :** `0.5`")

# ------------------------------------------------
# User Inputs
# ------------------------------------------------
st.subheader(" Enter Tumor Features")

col1, col2 = st.columns(2)

with col1:
    mean_radius      = st.slider("Mean Radius",              6.0,  30.0, 14.0, 0.1)
    mean_texture     = st.slider("Mean Texture",             9.0,  40.0, 19.0, 0.1)
    mean_perimeter   = st.slider("Mean Perimeter",          43.0, 190.0, 92.0, 0.5)
    mean_area        = st.slider("Mean Area",               143.0,2500.0,654.0, 1.0)
    mean_smoothness  = st.slider("Mean Smoothness",          0.05,  0.17, 0.10, 0.001)

with col2:
    mean_compactness = st.slider("Mean Compactness",         0.02,  0.35, 0.10, 0.001)
    mean_concavity   = st.slider("Mean Concavity",           0.00,  0.43, 0.09, 0.001)
    mean_concave_pts = st.slider("Mean Concave Points",      0.00,  0.20, 0.05, 0.001)
    mean_symmetry    = st.slider("Mean Symmetry",            0.10,  0.30, 0.18, 0.001)
    mean_fractal     = st.slider("Mean Fractal Dimension",   0.04,  0.10, 0.06, 0.001)

# ------------------------------------------------
# Prediction
# ------------------------------------------------
if st.button(" Predict Tumor Type"):

    input_data = np.array([[
        mean_radius, mean_texture, mean_perimeter, mean_area,
        mean_smoothness, mean_compactness, mean_concavity,
        mean_concave_pts, mean_symmetry, mean_fractal
    ]])

    prediction  = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        result     = " Benign Tumor"
        message    = " The tumor appears to be Benign (non-cancerous)."
        confidence = probability[1] * 100
    else:
        result     = " Malignant Tumor"
        message    = " The tumor appears to be Malignant. Please consult a specialist."
        confidence = probability[0] * 100

    st.markdown(
        f"""
        <div class='prediction-box'>
            {result}
            <br><br>
            <span>{message}</span>
            <br><br>
            Prediction Confidence : {confidence:.2f}%
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------
# Feature Information
# ------------------------------------------------
st.markdown("---")
st.subheader(" Feature Meanings")

with st.expander("Mean Radius"):
    st.write("Mean of distances from center to points on the perimeter of the cell nucleus.")

with st.expander("Mean Texture"):
    st.write("Standard deviation of gray-scale values of the cell nucleus image.")

with st.expander("Mean Perimeter"):
    st.write("Mean size of the core tumor perimeter.")

with st.expander("Mean Area"):
    st.write("Mean area of the cell nucleus.")

with st.expander("Mean Smoothness"):
    st.write("Mean of local variation in radius lengths.")

with st.expander("Mean Compactness"):
    st.write("Mean of perimeter² / area − 1.0.")

with st.expander("Mean Concavity"):
    st.write("Mean severity of concave portions of the contour.")

with st.expander("Mean Concave Points"):
    st.write("Mean number of concave portions of the contour.")

with st.expander("Mean Symmetry"):
    st.write("Symmetry of the cell nucleus.")

with st.expander("Mean Fractal Dimension"):
    st.write("'Coastline approximation' − 1 (complexity of the boundary).")

# ------------------------------------------------
# Footer
# ------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4> Built using Streamlit, Scikit-Learn & GridSearchCV </h4>
    </center>
    """,
    unsafe_allow_html=True
)
