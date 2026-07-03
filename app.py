import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# ----------------- LOAD MODEL SAFELY -----------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "sc.pkl")

model = pickle.load(open(MODEL_PATH, "rb"))
sc = pickle.load(open(SCALER_PATH, "rb"))

# ----------------- UI -----------------
st.title("Diabetic Patient Prediction")

col1, col2 = st.columns(2)

with col1:
    Pregnancies = st.slider("Pregnancies", 0, 17, 1)
    BloodPressure = st.slider("Blood Pressure", 40, 140, 72)
    Insulin = st.slider("Insulin", 15, 300, 80)
    DiabetesPedigreeFunction = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.05,
        max_value=3.0,
        value=0.47,
        step=0.001,
        format="%.3f"
    )

with col2:
    Glucose = st.slider("Glucose", 50, 200, 120)
    SkinThickness = st.slider("Skin Thickness", 7, 99, 20)
    BMI = st.slider("BMI", 18.0, 50.0, 32.0, step=0.1)
    Age = st.slider("Age", 21, 81, 33)

# ----------------- PREDICTION -----------------
if st.button("Predict"):

    columns = [
        'Pregnancies', 'Glucose', 'BloodPressure',
        'SkinThickness', 'Insulin', 'BMI',
        'DiabetesPedigreeFunction', 'Age'
    ]

    myinput = pd.DataFrame([[
        Pregnancies, Glucose, BloodPressure,
        SkinThickness, Insulin, BMI,
        DiabetesPedigreeFunction, Age
    ]], columns=columns)

    # scale input
    myinput_scaled = sc.transform(myinput)
    myinput_scaled = pd.DataFrame(myinput_scaled, columns=columns)

    # prediction
    result = model.predict(myinput_scaled)

    if result[0] == 0:
        st.error("No, patient is not diabetic")
    else:
        st.success("Yes, patient is diabetic")
