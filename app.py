import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title="Dean's Dilemma – Placement Prediction", layout="centered")
st.title("🎓 Dean's Dilemma – Placement Prediction")

MODEL_FILE = "dean_model.pkl"
FEATURE_FILE = "feature_columns.json"

# ---- Load model ----
model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
if model is not None:
    st.success("✅ Model loaded successfully")
else:
    st.error("❌ Model file not found: " + MODEL_FILE)

# ---- Load feature list ----
feature_cols = None
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

if not feature_cols:
    st.error("❌ Feature list not found or empty: " + FEATURE_FILE)
    st.stop()

st.header("Enter Candidate Profile")

st.write(
    "Provide values for each input feature used in the model. "
    "These are the same columns you used while training the model."
)

# Dynamically create numeric inputs for each feature
inputs = {}
for col in feature_cols:
    # Default value 0.0 — adjust later if you want smarter defaults
    inputs[col] = st.number_input(col, value=0.0)

input_df = pd.DataFrame([inputs])

st.subheader("Input Preview")
st.dataframe(input_df)

if st.button("🔍 Predict Placement"):
    if model is None:
        st.error("Model not loaded.")
    else:
        X_pred = input_df[feature_cols]

        pred = model.predict(X_pred)[0]
        prob = None
        if hasattr(model, "predict_proba"):
            # Assuming class '1' = Placed, '0' = Not Placed
            prob = model.predict_proba(X_pred)[0][1]

        if int(pred) == 1:
            if prob is not None:
                st.success(f"✅ The candidate is LIKELY to be PLACED (Prob: {prob:.2f})")
            else:
                st.success("✅ The candidate is LIKELY to be PLACED")
        else:
            if prob is not None:
                st.error(f"⚠️ The candidate is UNLIKELY to be placed (Prob: {prob:.2f})")
            else:
                st.error("⚠️ The candidate is UNLIKELY to be placed")
