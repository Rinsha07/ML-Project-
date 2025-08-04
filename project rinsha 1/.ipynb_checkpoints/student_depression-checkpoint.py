import streamlit as st
import numpy as np
import joblib

# Load trained model and preprocessing objects
model = joblib.load("studentdepression.pkl")
scaler = joblib.load("scaler.pkl")

# Load encoders
le_gender = joblib.load("le.pkl")
le_city = joblib.load("le1.pkl")
le_prof = joblib.load("le2.pkl")
le_diet = joblib.load("le3.pkl")
le_degree = joblib.load("le4.pkl")
le_suicidal = joblib.load("le5.pkl")
le_family = joblib.load("le6.pkl")
le_sleep = joblib.load("le7.pkl")
le_finance = joblib.load("le8.pkl")

st.title("🎓 Student Depression Risk Prediction")

st.markdown("Fill out the details below to assess the risk of depression:")

# Categorical Inputs
gender = st.selectbox("Gender", le_gender.classes_)
city = st.selectbox("City", le_city.classes_)
profession = st.selectbox("Profession", le_prof.classes_)
diet = st.selectbox("Dietary Habits", le_diet.classes_)
degree = st.selectbox("Degree", le_degree.classes_)
suicidal = st.selectbox("Have you ever had suicidal thoughts?", le_suicidal.classes_)
family = st.selectbox("Family History of Mental Illness", le_family.classes_)
sleep = st.selectbox("Sleep Duration", le_sleep.classes_)
financial = st.selectbox("Financial Stress", le_finance.classes_)

# Numerical Inputs
age = st.slider("Age", 15, 60, 22)
academic_pressure = st.slider("Academic Pressure (1-5)", 1, 5, 3)
work_pressure = st.slider("Work Pressure (1-5)", 1, 5, 3)
cgpa = st.number_input("CGPA", 0.0, 10.0, 7.5)
study_sat = st.slider("Study Satisfaction (1-5)", 1, 5, 3)
job_sat = st.slider("Job Satisfaction (1-5)", 0, 5, 2)
study_hours = st.slider("Work/Study Hours per day", 0.0, 16.0, 4.0)

# Encode categoricals
encoded_inputs = [
    le_gender.transform([gender])[0],
    age,
    le_city.transform([city])[0],
    le_prof.transform([profession])[0],
    academic_pressure,
    work_pressure,
    cgpa,
    study_sat,
    job_sat,
    le_sleep.transform([sleep])[0],
    le_diet.transform([diet])[0],
    le_degree.transform([degree])[0],
    le_suicidal.transform([suicidal])[0],
    study_hours,
    le_finance.transform([financial])[0],
    le_family.transform([family])[0]
]

# Convert to 2D array for prediction
X_input = np.array([encoded_inputs])
X_scaled = scaler.transform(X_input)

# Predict
if st.button("Predict Depression Risk"):
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0]

    st.subheader("Prediction:")
    st.write("Yes" if prediction == 1 else "No")

#    st.subheader("Confidence:")
#    st.write(f"Low Risk: {probability[0]*100:.2f}%")
#    st.write(f"High Risk: {probability[1]*100:.2f}%")
