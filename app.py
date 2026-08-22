import streamlit as st
import pandas as pd
import numpy as np
import joblib


# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="wide"
)


# -------------------------------
# Load Model and Dataset
# -------------------------------

model = joblib.load(
    "MODEL/random_forest_model.pkl"
)

df = pd.read_csv(
    "DATASET/CLEANED/Training_cleaned.csv"
)

symptoms = df.drop(
    columns=["prognosis"]
).columns.tolist()


# -------------------------------
# Title
# -------------------------------

st.title("🩺 Disease Prediction System")

st.write(
    "Select your symptoms and the machine learning "
    "model will predict the most likely disease."
)


# -------------------------------
# Symptom Selection
# -------------------------------

selected_symptoms = st.multiselect(
    "Select your symptoms:",
    symptoms
)


# -------------------------------
# Prediction
# -------------------------------

if st.button("Predict Disease"):

    if len(selected_symptoms) == 0:

        st.warning(
            "Please select at least one symptom."
        )

    else:

        # Create input vector
        input_data = [0] * len(symptoms)

        # Set selected symptoms to 1
        for symptom in selected_symptoms:

            index = symptoms.index(symptom)

            input_data[index] = 1

        # Convert input into DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=symptoms
        )

        # Make prediction with probability
        prediction = model.predict(input_df)
        probabilities = model.predict_proba(input_df)[0]
        classes = model.classes_

        # Get top disease and confidence
        top_index = np.argmax(probabilities)
        top_disease = classes[top_index]
        top_confidence = probabilities[top_index] * 100

        # Display main prediction with confidence
        st.success(
            f"🩺 Predicted Disease: **{top_disease}**"
        )

        st.metric(
            label="Confidence",
            value=f"{top_confidence:.1f}%"
        )

        st.divider()

        # Get top 5 probable diseases
        top_5_indices = np.argsort(probabilities)[::-1][:5]

        st.subheader("📊 Top 5 Possible Diseases")

        for rank, idx in enumerate(top_5_indices, 1):
            disease_name = classes[idx]
            confidence = probabilities[idx] * 100

            if confidence < 0.1:
                break

            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(
                    min(confidence / 100, 1.0),
                    text=f"{rank}. {disease_name}"
                )
            with col2:
                st.write(f"**{confidence:.1f}%**")


# -------------------------------
# Disclaimer
# -------------------------------

st.info(
    "⚠️ This application is an educational machine learning "
    "project and is not a substitute for professional "
    "medical diagnosis."
)