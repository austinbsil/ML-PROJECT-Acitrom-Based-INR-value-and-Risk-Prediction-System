import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="INR Risk & Dose Predictor",
    layout="centered"
)

st.title("🩺 INR → Risk & Acitrom Dose Prediction")

#Load Models
@st.cache_resource
def load_artifacts():
    dose_model = pickle.load(open("dose_model.pkl", "rb"))
    risk_model = pickle.load(open("risk_model.pkl", "rb"))
    gender_encoder = pickle.load(open("gender_encoder.pkl", "rb"))
    diet_encoder = pickle.load(open("diet_encoder.pkl", "rb"))
    return dose_model, risk_model, gender_encoder, diet_encoder

dose_model, risk_model, gender_encoder, diet_encoder = load_artifacts()

# ---------------- User Inputs ----------------
st.subheader("🔢 Patient Details")

age = st.number_input("Age", 18, 100, 55)
weight = st.number_input("Weight (kg)", 30.0, 150.0, 70.0)
before_inr = st.number_input("Current INR (Before Dose)", 0.5, 12.0, 2.5)


after_inr = st.number_input("Predicted/After INR", 0.5, 12.0, 2.5)
previous_dose = st.selectbox(
    "Previous Acitrom Dose (mg)",
    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
)

dose_adjustment = st.number_input("Dose Adjustment (mg)", -2.0, 2.0, 0.0)
recommended_dose_input = st.number_input("Recommended Dose (Input Feature)", 0.5, 10.0, 2.5)

gender = st.selectbox("Gender", ["Male", "Female"])
diet_type = st.selectbox(
    "Diet Type",
    ["Low_VitaminK", "Normal", "VitaminK_Rich"]
)

target_inr = st.slider("Target INR", 2.0, 3.5, 2.5)

# ---------------- Prediction ----------------
# ---------------- Prediction ----------------
if st.button("🔮 Predict Risk & Dose"):

    try:
        
        gender_encoded = gender_encoder.transform([gender])[0]
        diet_encoded = diet_encoder.transform([diet_type])[0]

        
        input_dict = {
            "age": age,
            "weight_kg": weight,
            "before_inr": before_inr,
            "after_inr": after_inr,
            "previous_dose_mg": previous_dose,
            "dose_adjustment_mg": dose_adjustment,
            "recommended_dose_mg": recommended_dose_input,
            "target_inr": target_inr,
            "gender": gender_encoded,
            "diet_type": diet_encoded
        }

        
        model_features = dose_model.feature_names_in_

        
        input_df = pd.DataFrame([[input_dict[col] for col in model_features]],
                                columns=model_features)

        # Predictions
        predicted_dose = dose_model.predict(input_df)[0]
        predicted_risk = risk_model.predict(input_df)[0]

        st.subheader("📊 Prediction Results")
        st.success(f"💊 Recommended Dose: {predicted_dose:.2f} mg/day")

        if str(predicted_risk).lower() == "high":
            st.error("⚠️ Risk Level: HIGH")
        elif str(predicted_risk).lower() == "medium":
            st.warning("⚠️ Risk Level: MEDIUM")
        else:
            st.info("✅ Risk Level: LOW")

    except Exception as e:
        st.error(f"Prediction Error: {e}")