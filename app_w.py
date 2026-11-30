
import streamlit as st
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

# Page configuration
st.set_page_config(
    page_title="Wine Classification",
    page_icon="🍷",
    layout="centered"
)

st.title("🍷 Wine Classification App")

st.write(
    "Enter the chemical properties of wine "
    "to predict its cultivar."
)

# Load dataset
wine = load_wine()

X = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

y = wine.target

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

st.subheader("Enter Wine Features")

# User inputs
input_values = []

for feature in wine.feature_names:
    value = st.number_input(
        feature.replace("_", " ").title(),
        min_value=float(X[feature].min()),
        max_value=float(X[feature].max()),
        value=float(X[feature].median())
    )

    input_values.append(value)

# Prediction button
if st.button("Predict Wine Class"):

    input_df = pd.DataFrame(
        [input_values],
        columns=wine.feature_names
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    st.success(
        f"Predicted Class: {wine.target_names[prediction]}"
    )

    st.write("Prediction probabilities:")

    st.bar_chart(
        pd.DataFrame({
            "Probability": probabilities
        }, index=wine.target_names)
    )

st.info(
    "This is an educational ML demonstration, "
    "not a wine-quality assessment."
)
