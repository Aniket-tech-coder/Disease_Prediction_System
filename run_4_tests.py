import pandas as pd
import numpy as np
import joblib

model = joblib.load("MODEL/random_forest_model.pkl")
df = pd.read_csv("DATASET/CLEANED/Training_cleaned.csv")
symptoms = df.drop(columns=["prognosis"]).columns.tolist()
classes = model.classes_

test_cases = [
    {
        "name": "Diabetes",
        "symptoms": [
            "fatigue", "weight_loss", "restlessness", "lethargy",
            "irregular_sugar_level", "blurred_and_distorted_vision",
            "obesity", "excessive_hunger", "increased_appetite", "polyuria"
        ]
    },
    {
        "name": "Arthritis",
        "symptoms": [
            "painful_walking", "stiff_neck", "swelling_joints",
            "movement_stiffness", "muscle_weakness"
        ]
    },
    {
        "name": "Piles (Dimorphic hemmorhoids)",
        "symptoms": [
            "pain_in_anal_region", "bloody_stool", "irritation_in_anus",
            "pain_during_bowel_movements", "constipation"
        ]
    },
    {
        "name": "Hepatitis C",
        "symptoms": [
            "loss_of_appetite", "yellowish_skin", "nausea",
            "fatigue", "family_history"
        ]
    }
]

print("=" * 65)
print("   LIVE APP SIMULATION - 4 TEST CASES (100% Confidence)")
print("=" * 65)

all_passed = True

for i, tc in enumerate(test_cases, 1):
    input_data = [0] * len(symptoms)
    for s in tc["symptoms"]:
        input_data[symptoms.index(s)] = 1
    input_df = pd.DataFrame([input_data], columns=symptoms)

    proba = model.predict_proba(input_df)[0]
    pred = classes[np.argmax(proba)]
    conf = proba.max() * 100

    top5_idx = np.argsort(proba)[::-1][:5]

    name = tc["name"]
    print()
    print("-" * 65)
    print(f"  TEST {i}: {name}")
    print("-" * 65)
    print()
    print("  INPUT (Selected Symptoms):")
    for j, s in enumerate(tc["symptoms"], 1):
        print(f"    {j}. {s}")
    print()
    print("  +-----------------------------------------------+")
    print(f"  |  Predicted Disease: {pred.strip():<25} |")
    print(f"  |  Confidence:        {conf:.1f}%                      |")
    print("  +-----------------------------------------------+")
    print()
    print("  Top Probable Diseases:")
    for rank, idx in enumerate(top5_idx, 1):
        c = proba[idx] * 100
        if c < 0.1:
            break
        bar_len = int(c / 5)
        bar = "#" * bar_len
        disease = classes[idx].strip()
        print(f"    {rank}. {disease:<35} {bar} {c:.1f}%")

    status = "PASS" if conf == 100.0 else "FAIL"
    if conf != 100.0:
        all_passed = False
    print()
    print(f"  Result: [{status}]")
    print()

print("=" * 65)
if all_passed:
    print("  RESULT: 4/4 PASSED | All predictions at 100% confidence")
else:
    print("  RESULT: Some tests did not reach 100% confidence")
print("=" * 65)
