import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle as pkl

# Load the trained model

model = tf.keras.models.load_model("model.h5")


## Load Encoder and Scalers

with open("label_encoder_gener.pkl", "rb") as file:
    label_encoder_gender = pkl.load(file)

with open("one_hot_encoder_Geo.pkl", "rb") as file:
    ohe_encoder_geo = pkl.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pkl.load(file)

## Streamlit app

st.title("Customer Churn Prediction")

## User Input

geography = st.selectbox("Geography", ohe_encoder_geo.categories_[0])
gender = st.selectbox("Gender", label_encoder_gender.classes_)
age = st.slider("Age", 18, 92)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
estimated_salary = st.number_input("Estimated Salary")
tenure = st.slider("Tenure", 0, 10)
num_of_Products = st.slider("Number of Products", 1, 4)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_number = st.selectbox("Is Active Number", [0, 1])

## Prepare Input Data
input_data =pd.DataFrame( {
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]], 
    'Age': [age], 
    'Tenure': [tenure], 
    'Balance': [balance], 
    'NumOfProducts': [num_of_Products],
    'HasCrCard': [has_cr_card], 
    'IsActiveMember': [is_active_number], 
    'EstimatedSalary': [estimated_salary]
})

geo_encoded = ohe_encoder_geo.transform([[geography]]).toarray() 
geo_encoded_df = pd.DataFrame(geo_encoded, columns= ohe_encoder_geo.get_feature_names_out(["Geography"]))

# Combine OH encoded column wiht input data
input_data= pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis = 1)

# Scale the data
input_data_scaled = scaler.transform(input_data)

# Predict Churn
pred = model.predict(input_data_scaled)
pred_prob = pred[0][0]

pred_prob = float(pred_prob)
st.write(f"Customer Churn Probability: {pred_prob:.2f}")


if pred_prob > 0.5:
    st.write("The Customer is likely to Churn..")
else:
    st.write("The Customer is not likely to Churn..")

















