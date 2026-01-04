# =====================================
# app.py
# =====================================
import streamlit as st
import numpy as np
import joblib

# =====================================
# 1. Load the trained model
# =====================================
model = joblib.load("iris_random_forest_model.joblib")

# =====================================
# 2. Streamlit App UI
# =====================================
st.title("🌸 Iris Flower Prediction App")
st.write("Enter the features of Iris flower to get prediction")

# User Inputs
sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width  = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width  = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

# Button to predict
if st.button("Predict"):
    # Prepare input for model
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Load model features were scaled
    # If model used scaling, make sure to scale input before prediction
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    
    # In this app we assume scaler is same as training, so for demo:
    # (In real app, save scaler and load it)
    # Here we scale using the same mean/std as iris dataset
    from sklearn.datasets import load_iris
    iris = load_iris()
    X_scaled = scaler.fit(iris.data)  # just to get mean/std
    features_scaled = scaler.transform(features)

    # Prediction
    prediction = model.predict(features_scaled)
    classes = ['Setosa', 'Versicolor', 'Virginica']
    predicted_class = classes[prediction[0]]

    st.success(f"Predicted Iris Class: {predicted_class}")
