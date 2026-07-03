import streamlit as st
import numpy as np
import pandas as pd
import pickle

# Load model and scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("sc.pkl", "rb") as f:
    sc = pickle.load(f)

st.title("🩺 Diabetic Patient Prediction")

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

if st.button("Predict"):

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

    data = pd.DataFrame([[Pregnancies, Glucose, BloodPressure,
                          SkinThickness, Insulin, BMI,
                          DiabetesPedigreeFunction, Age]],
                        columns=columns)

    data = sc.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("🔴 Yes, Patient is Diabetic")
    else:
        st.success("🟢 No, Patient is Not Diabetic")