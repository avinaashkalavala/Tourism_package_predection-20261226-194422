import os
import streamlit as st
import pandas as pd
import joblib
from multiprocessing import Value

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "tourism_package_predection_v1.joblib")
model = joblib.load(model_path)

st.title("Tourism Package Prediction App")
st.write("""
This application predicts the likelihood of a  tourism package based on its operational parameters.
Enter the Details  and configuration data below to get a prediction.
""")

Age              = st.number_input(
    "Age", min_value=18, max_value =100, value=35, step=1)
CityTier         = st.selectbox(
    "CityTier", [1,2,3]
)
DurationOfPitch  = st.number_input(
    "DurationOfPitch", 1, 10, 2
)
Gender           = st.selectbox("Gender", ["Male", "Female"])
TypeofContact    = st.selectbox(
    "Type of contact",
     ["Self Enquiry","Company Invited"])

ProductPitched   = st.selectbox(
    "Product Pitched",
     ["Basic","Standard","Deluxe","king","Super Deluxe"]
)
Occupation       = st.selectbox(
    "Occupation", 
     ["Salaried","Free Lancer","Small Business", "Large  Business"]
)

MartialStatus  = st.selectbox(
    "Marital Status",
     ["Single", "Married", "Divorced"]
)
Designation    = st.selectbox(
    "Designation",
     ["Executive", "Manager", "Senior Manager", "AVP","VP"]
)
NumberOfPersonVisiting = st.number_input(
    "NumberOfPersonVisiting", 1, 10, 2)
NumberOfFollowups = st.number_input(
    "NumberOfFollowups", 1, 10, 2
)
PreferredPropertyStar = st.number_input(
    "PreferredPropertyStar", 1, 5, 3
)

NumberOfTrips = st.number_input(
    "NumberOfTrips", 1, 10, 2
)

Passport = st.selectbox(
    "Passport", [0,1])
PitchSatisfactionScore = st.number_input(
    "PitchSatisfactionScore", 1, 5,)
OwnCar = st.selectbox(
    "OwnCar", [0,1])
NumberOfChildrenVisiting = st.number_input(
    "NumberOfChildrenVisiting", 0, 10, 2)
MonthlyIncome = st.number_input(
    "MonthlyIncome", min_value=17926, max_value =100000, value=28496, step=1)

input_data = pd.DataFrame([{
    "Age": Age,
    "CityTier": CityTier,
    "DurationOfPitch": DurationOfPitch,
    "Gender": Gender,
    "Designation": Designation,
    "TypeofContact": TypeofContact,
    "ProductPitched": ProductPitched,
    "Occupation": Occupation,
    "MaritalStatus": MartialStatus,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "PreferredPropertyStar": PreferredPropertyStar,
    "NumberOfTrips": NumberOfTrips,
    "Passport": Passport,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "OwnCar": OwnCar,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "MonthlyIncome": MonthlyIncome
}])

if st.button("Predict Package"):
    prediction = model.predict(input_data)[0]
    st.subheader("Prediction Result:")

    if prediction==1:
      st.succes("Customer is likely to purchase the package.")
    else:
      st.info("Customer is unlikely to purchase the package.")
