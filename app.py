# app.py
import streamlit as st
import joblib
import numpy as np

# --- 1. Page Configuration ---
# Set the page title and a fun emoji 💨
st.set_page_config(page_title="AQI Predictor", page_icon="💨")

# --- 2. Load the Model ---
# We use @st.cache_resource to load the model only once, which speeds up the app.
@st.cache_resource
def load_model():
    try:
        model = joblib.load("aqi_model.joblib")
        return model
    except FileNotFoundError:
        st.error("Model file not found. Please run train.py to create the model.")
        return None

model = load_model()

# --- 3. Build the User Interface ---
st.title("💨 Air Quality (CO) Predictor")
st.write("""
This app predicts the average **Carbon Monoxide (CO)** level for tomorrow
based on today's weather and CO levels.
""")

# Only show the rest of the app if the model loaded successfully
if model is not None:
    # --- 4. Create Input Fields ---
    st.header("Enter Today's Measurements")

    # Use columns for a cleaner layout
    col1, col2 = st.columns(2)

    with col1:
        # Input for CO
        co_today = st.number_input(
            label="CO Today (mg/m³)", 
            min_value=0.0, 
            max_value=12.0, 
            value=2.5,  # A sensible default
            step=0.1,
            help="Enter the average Carbon Monoxide level for today."
        )
    
        # Input for Temperature
        temp_today = st.number_input(
            label="Temperature Today (°C)", 
            min_value=-20.0, 
            max_value=50.0, 
            value=15.0, 
            step=0.5,
            help="Enter the average temperature in Celsius for today."
        )
    
    with col2:
        # Input for Relative Humidity
        rh_today = st.number_input(
            label="Relative Humidity Today (%)", 
            min_value=0.0, 
            max_value=100.0, 
            value=45.0, 
            step=1.0,
            help="Enter the average relative humidity for today."
        )

    # --- 5. Prediction Logic ---
    # Create a button to trigger the prediction
    if st.button("Predict Tomorrow's CO Level", type="primary"):
        
        # Collect the inputs into a 2D array (as the model expects)
        features_array = np.array([[co_today, temp_today, rh_today]])

        # Make the prediction
        prediction = model.predict(features_array)
        predicted_co = prediction[0]

        # Display the result
        st.subheader("🎉 Prediction Result")
        st.success(f"**Predicted CO for Tomorrow:** {predicted_co:.2f} mg/m³")

        # Give the user some context on the number
        if predicted_co < 1.0:
            st.info("This is a **Good** air quality level.")
        elif predicted_co < 3.0:
            st.info("This is a **Moderate** air quality level.")
        else:
            st.warning("This is an **Unhealthy for Sensitive Groups** level.")