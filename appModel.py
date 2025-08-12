import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
loaded_model = joblib.load("jiofin_model.pkl")
loaded_scaler = joblib.load("jiofin_scaler.pkl")

# App title
st.title("📈 Jio Financial Price Movement Prediction")

# Feature names
feature_names = ['Open Price', 'High Price', 'Low Price', 'Close Price', 'Volume']

# Input fields for user
st.subheader("Enter Stock Data")
open_price = st.number_input("Open Price", value=3000.0, format="%.2f")
high_price = st.number_input("High Price", value=3050.0, format="%.2f")
low_price = st.number_input("Low Price", value=2980.0, format="%.2f")
close_price = st.number_input("Close Price", value=3040.0, format="%.2f")
volume = st.number_input("Volume", value=500000)

# Predict button
if st.button("Predict Movement"):
    # Create DataFrame
    sample_data = {
        "Open Price": open_price,
        "High Price": high_price,
        "Low Price": low_price,
        "Close Price": close_price,
        "Volume": volume
    }
    sample_df = pd.DataFrame([sample_data])[feature_names]

    # Scale data
    sample_scaled = loaded_scaler.transform(sample_df)

    # Predict
    sample_pred = loaded_model.predict(sample_scaled)

    # Output
    if sample_pred[0] == 1:
        st.success("📊 Prediction: Price will go **UP** 📈")
    else:
        st.error("📊 Prediction: Price will go **DOWN** 📉")
