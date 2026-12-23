import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import joblib

model = tf.keras.models.load_model('./model.h5')
one_hot_geo = joblib.load('one_hot_encoder_geo.pkl')
label_encoder_gender = joblib.load('label_encoder_gender.pkl')
scalar = joblib.load('scalar.pkl')

st.title('Customer Churn Prediction')

geography = st.selectbox('Geography', one_hot_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age',18,92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure',0,10)
num_of_products = st.slider('Number of Products',1,4)
has_cr_card = st.selectbox('Has Credit Card',[0,1])
is_active_member = st.selectbox('Is Active Member',[0,1])

input_data = pd.DataFrame({
    'CreditScore' : [credit_score],
    'Gender' : [label_encoder_gender.transform([gender])[0]],
    'Age' : [age],
    'Tenure' : [tenure],
    'Balance' : [balance],
    'NumOfProducts' : [num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember' : [is_active_member],
    'EstimatedSalary' : [estimated_salary],
})

geo_encoded = one_hot_geo.transform([[geography]])
geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=one_hot_geo.get_feature_names_out(['Geography'])
)

input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

input_scaled = scalar.transform(input_data)

prediction = model.predict(input_scaled)
prediction_Prob = prediction[0][0]

if prediction_Prob > 0.5:
    st.write("The customer is likely to churn.")
else :
    st.write("The customer is not likely to churn.")