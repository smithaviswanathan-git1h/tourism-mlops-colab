import os
import joblib
import pandas as pd
import streamlit as st

# Load the model committed by the pipeline (it sits next to this file)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.joblib")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Wellness Tourism Package Purchase Predictor")
st.write(
    "Predict whether a customer is likely to purchase the newly introduced "
    "Wellness Tourism Package before contacting them."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please make sure the GitHub Actions pipeline has run "
        "and committed best_model.joblib to tourism_project/deployment/."
    )
    st.stop()

model = load_model()

# ---------------- Customer details ----------------
st.subheader("Customer Details")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    type_of_contact = st.selectbox("Type of Contact", ["Company Invited", "Self Inquiry"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
with col2:
    num_person = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
    num_children = st.number_input("Children Visiting (under 5)", min_value=0, max_value=5, value=0)
    prop_star = st.selectbox("Preferred Property Star Rating", [3, 4, 5])
    num_trips = st.number_input("Number of Trips Annually", min_value=1, max_value=25, value=3)
    passport = st.selectbox("Passport (0: No, 1: Yes)", [0, 1])
    own_car = st.selectbox("Owns a Car (0: No, 1: Yes)", [0, 1])
    monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=25000, step=500)

# ---------------- Interaction details ----------------
st.subheader("Customer Interaction Details")
col3, col4 = st.columns(2)
with col3:
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
with col4:
    num_followups = st.number_input("Number of Follow-ups", min_value=1, max_value=10, value=3)
    duration_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=150, value=15)

# Column names must match the training data exactly
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person,
    "PreferredPropertyStar": prop_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": passport,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
    "PitchSatisfactionScore": pitch_satisfaction,
    "ProductPitched": product_pitched,
    "NumberOfFollowups": num_followups,
    "DurationOfPitch": duration_pitch,
}])

if st.button("Predict Likelihood"):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"Likely to purchase the Wellness Tourism Package. Probability: {proba:.2%}")
    else:
        st.warning(f"Unlikely to purchase the Wellness Tourism Package. Probability: {proba:.2%}")
