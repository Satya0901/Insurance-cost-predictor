import streamlit as st
import pandas as pd
import numpy as np
import joblib


st.set_page_config(
    page_title="Insurance Predictor",
    page_icon="🏥",
    layout="wide"
)


model = joblib.load('final_rf_model.pkl')
scaler = joblib.load('scaler.pkl')
ohe = joblib.load('ohe.pkl')


with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3062/3062063.png", width=100)
    st.title("User Profile")
    st.write("Adjust the sliders to see how your premium changes in real-time.")
    
    age = st.slider("Age", 18, 100, 30)
    bmi = st.slider("BMI (Body Mass Index)", 10.0, 55.0, 24.5)
    children = st.select_slider("Dependents", options=[0, 1, 2, 3, 4, 5])
    
    st.divider()
    
    sex = st.radio("Gender", ["female", "male"], horizontal=True)
    smoker = st.radio("Smoker Status", ["no", "yes"], horizontal=True)
    region = st.selectbox("Geographic Region", ["southwest", "southeast", "northwest", "northeast"])

st.title(" Health Insurance Premium Estimator")


col_result, col_details = st.columns([1, 1], gap="large")

with col_result:
    st.subheader("Estimated Annual Cost")
    
    
    input_data = pd.DataFrame([[age, sex, bmi, children, smoker, region]], 
                               columns=['age', 'sex', 'bmi', 'children', 'smoker', 'region'])
    
    
    input_data['sex'] = input_data['sex'].map({'female': 0, 'male': 1})
    input_data['smoker'] = input_data['smoker'].map({'no': 0, 'yes': 1})
    region_map = {'southwest': 0, 'southeast': 1, 'northwest': 2, 'northeast': 3}
    input_data['region'] = input_data['region'].map(region_map)
    
    
    encoded_array = ohe.transform(input_data[['sex', 'smoker', 'region']])
    encoded_df = pd.DataFrame(encoded_array, columns=ohe.get_feature_names_out(['sex', 'smoker', 'region']))
    
    
    final_input = pd.concat([input_data[['age', 'bmi', 'children']], encoded_df], axis=1)
    final_input_scaled = scaler.transform(final_input)
    
    
    prediction_log = model.predict(final_input_scaled)
    prediction = np.expm1(prediction_log)[0]

    
    st.metric(label="Calculated Premium", value=f"${prediction:,.2f}", delta_color="inverse")
    
    
    if smoker == "yes":
        st.warning("⚠️ Smoking status is the primary driver of your high premium.")
    if bmi > 30:
        st.error("⚠️ BMI over 30 is categorized as high-risk by insurance providers.")

with col_details:
    st.subheader("Input Breakdown")
    
    tab1, tab2 = st.tabs(["Patient Profile", "Model Insights"])
    
    with tab1:
        st.write(f"**Age Group:** {'Senior' if age > 55 else 'Adult'}")
        st.write(f"**BMI Category:** {'Obese' if bmi >= 30 else 'Overweight' if bmi >= 25 else 'Healthy'}")
        st.write(f"**Family Size:** {children} Children")
        
    with tab2:
        st.write("The model used the following scaled features for calculation:")
        
        
        try:
            model_cols = joblib.load('columns.pkl')
        except:
            model_cols = [f"Feature {i}" for i in range(final_input_scaled.shape[1])]
            
        scaled_df = pd.DataFrame(final_input_scaled, columns=model_cols)
        
        st.table(scaled_df.T.rename(columns={0: 'Scaled Value'}))

st.divider()
st.caption("Developed by Satya Swarup Sahoo")