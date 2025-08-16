import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")

st.title("🌸 Iris Flower Species Predictor")
st.write("Enter the flower details below:")


sepal_length = st.number_input("Sepal length (cm)", min_value=0.0)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0)
petal_length = st.number_input("Petal length (cm)", min_value=0.0)
petal_width = st.number_input("Petal width (cm)", min_value=0.0)

if st.button("Predict Species"):
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(features)[0]
    species = ["Setosa", "Versicolor", "Virginica"][prediction]
    st.success(f"The predicted species is: **{species}**")

