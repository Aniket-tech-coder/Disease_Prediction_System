import pandas as pd
import joblib

# Load cleaned training data
df = pd.read_csv("DATASET/CLEANED/Training_cleaned.csv")

# Get symptom columns
symptoms = df.drop(columns=["prognosis"]).columns.tolist()

print("Number of symptoms:", len(symptoms))

# Load Random Forest model
model = joblib.load("MODEL/random_forest_model.pkl")

print("Model loaded successfully!")