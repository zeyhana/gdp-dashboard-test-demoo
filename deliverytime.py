import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Delivery Time Prediction", layout="wide")

# Title
st.title("📦 Food Delivery Time Prediction (ETA)")
st.write("Simple Streamlit App for ETA Prediction using Random Forest Model")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Upload Data", "Predict ETA"])

# =========================
# 1. UPLOAD DATA
# =========================
if page == "Upload Data":
    st.header("📁 Upload Your Dataset")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully!")

        st.subheader("🔍 First 10 Rows")
        st.dataframe(df.head(10))

        st.subheader("📊 Data Summary")
        st.write(df.describe())

        st.subheader("📌 Column Information")
        st.write(df.dtypes)


# =========================
# 2. PREDICT ETA
# =========================
elif page == "Predict ETA":

    st.header("⏱ Predict Delivery Time (ETA)")

    # Load model
    try:
        model = joblib.load("rf_tuned_model.pkl")
        st.success("Model loaded successfully!")
    except:
        st.error("Model file not found! Save your model as rf_tuned_model.pkl")
        st.stop()

    # Inputs
    col1, col2 = st.columns(2)

    with col1:
        distance = st.number_input("Distance (km)", min_value=0.1, format="%.1f")
        weather = st.selectbox("Weather", ["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Storm"])
        traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])

    with col2:
        prep_time = st.number_input("Preparation Time (minutes)", min_value=1)
        experience = st.number_input("Courier Experience (years)", min_value=0, step=1)
        time_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])

    # Encode categorical values manually (same as your LabelEncoder mapping)
    weather_map = {"Clear":0,"Cloudy":1,"Light Rain":2,"Heavy Rain":3,"Storm":4}
    traffic_map = {"Low":0,"Medium":1,"High":2}
    time_map = {"Morning":0,"Afternoon":1,"Evening":2,"Night":3}

    # Predict Button
    if st.button("Predict Delivery Time"):
        input_data = np.array([[
            distance,
            weather_map[weather],
            traffic_map[traffic],
            time_map[time_day],
            prep_time,
            experience
        ]])

        prediction = model.predict(input_data)[0]

        st.subheader("📌 Predicted Delivery Time (ETA):")
        st.success(f"⏱ {prediction:.2f} minutes")

