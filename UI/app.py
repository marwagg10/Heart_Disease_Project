import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load model
model_info = joblib.load('/content/final_model.pkl')
model = model_info["model"]
feature_names = model_info["features"]

# Scaling parameters (mean and std from UCI Cleveland dataset)
scale_params = {
    'age': {'mean': 54.35, 'std': 9.04},
    'oldpeak': {'mean': 1.04, 'std': 1.16},
    'ca': {'mean': 0.73, 'std': 1.02},
    'cp': {'mean': 0.97, 'std': 1.03},
    'thal': {'mean': 2.31, 'std': 0.61},
    'thalach': {'mean': 149.65, 'std': 22.91}
}

# User input
st.title('Heart Disease Risk Prediction')

# Input fields
age = st.number_input('Age', min_value=29, max_value=77, value=54)
cp = st.selectbox('Chest Pain Type', options=[0,1,2,3], format_func=lambda x: f"{x}: {'typical angina' if x==0 else 'atypical angina' if x==1 else 'non-anginal pain' if x==2 else 'asymptomatic'}")
thalach = st.number_input('Maximum Heart Rate Achieved (thalach)', min_value=71, max_value=202, value=150)
oldpeak = st.number_input('ST Depression (oldpeak)', min_value=0.0, max_value=6.2, value=1.0, step=0.1)
ca = st.number_input('Number of Major Vessels (ca)', min_value=0, max_value=3, value=0, step=1)
thal = st.selectbox('Thalassemia (thal)', options=[1,2,3], format_func=lambda x: f"{x}: {'normal' if x==1 else 'fixed defect' if x==2 else 'reversible defect'}")

# Prepare input dictionary
inputs = {
    'age': age,
    'oldpeak': oldpeak,
    'ca': ca,
    'cp': cp,
    'thal': thal,
    'thalach': thalach
}

if st.button('Predict'):
    # Scale inputs
    scaled_inputs = {}
    for feature, value in inputs.items():
        mean = scale_params[feature]['mean']
        std = scale_params[feature]['std']
        scaled_inputs[feature] = (value - mean) / std if std != 0 else value

    input_df = pd.DataFrame([scaled_inputs])

    try:
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]
        st.write(f'Prediction: {"Has heart disease" if pred == 1 else "No heart disease"} (Probability: {prob:.2f})')
    except ValueError as e:
        st.error(f"Prediction failed: {e}. Ensure features match.")

# Visualizations
st.subheader('📊Data Trends')
df = pd.read_csv('data_selected_heart_disease.csv')  # Adjust path if needed

# Example visualization: Histogram of Age (scaled, but for trends)
fig, ax = plt.subplots()
df['age'].hist(ax=ax, bins=20)
ax.set_title('Distribution of Age (Scaled)')
ax.set_xlabel('Scaled Age')
ax.set_ylabel('Frequency')
st.pyplot(fig)