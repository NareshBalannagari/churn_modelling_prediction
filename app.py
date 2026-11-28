import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder

model=tf.keras.models.load_model('model.h5')

# load the encoders
with open('label_encoder_gender.pkl', 'rb') as file:
  label_encoder_gender = pickle.load(file)
with open('one_hot_eocoder_geo.pkl', 'rb') as file:
  ohe_geo = pickle.load(file)
with open('scaler.pkl', 'rb') as file:
  scaler = pickle.load(file)

st.title('Customer Churn Prediction')

# use input
credit_score = st.slider('Credit Score', min_value=300, max_value=850)
geography = st.selectbox('Geography', ['France', 'Spain', 'Germany'])
gender = st.selectbox('Gender', ['Male', 'Female'])
age = st.slider('Age', min_value=18, max_value=100)
tenure = st.slider('Tenure', min_value=0, max_value=10)
balance = st.slider('Balance', min_value=0.0, max_value=250000.0)
num_of_products = st.slider('Number of Products', min_value=1, max_value=4)
has_cr_card = st.checkbox('Has Credit Card')
is_active_member = st.checkbox('Is Active Member')
estimated_salary = st.slider('Estimated Salary', min_value=0.0, max_value=200000.0)


input_data={
  
    'CreditScore':[credit_score],
    'Geography':[geography],
    'Gender':[label_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_of_products],
    'HasCrCard':[int(has_cr_card)],
    'IsActiveMember':[int(is_active_member)],
    'EstimatedSalary':[estimated_salary]
}

geo_encoded=ohe_geo.transform([[geography]]).toarray()
geo_encoded_df=pd.DataFrame(geo_encoded,columns=['Geo_France', 'Geo_Spain','Geo_Germany'])


input_data=pd.DataFrame(input_data)
input_data=pd.concat([input_data,geo_encoded_df],axis=1)
input_data=input_data.drop(columns=['Geography'])


input_data_scaled=scaler.transform(input_data)


prediction=model.predict(input_data_scaled)
prediction_proba=prediction[0][0]
print(prediction_proba)

if(prediction_proba>0.5):
  st.write('The customer is likely to churn')
else:
  st.write('The customer is not likely to churn')




