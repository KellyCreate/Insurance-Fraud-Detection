import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
from src.model_performance_visualization import display_model_performance

sys.path.append("../")

from src.utils import (base_policy_categories, year_categories, month_categories, week_of_month_categories, day_of_week_categories, accident_area_categories,
at_fault_categories, yes_no_categories, vehicle_make_categories, vehicle_category_categories, age_of_vehicle_categories, deductible_categories,
driver_rating_categories, sex_categories, marital_status_categories, agent_type_categories, address_change_claim_categories, policy_type_categories, process_and_predict) 

st.set_page_config(
    page_title="FraudShield AI 🚗🛡️",
    page_icon="🚗",
    layout="wide"
)

# ---------------------------
# APP HEADER
# ---------------------------
st.title("FraudShield AI 🚗🛡️")
st.subheader("An ML-powered Auto Insurance Fraud Detection System")
st.markdown("---")

# ---------------------------
# TABS SETUP
# ---------------------------
tab1, tab2 = st.tabs(
    ["🔍 Fraud Prediction", "📊 Model Performance"]
)

# ---------------------------
# TAB 1 - Fraud Prediction
# ---------------------------
with tab1:
    st.header("Fraud Prediction")
    st.write("Fill in claim details to predict fraud likelihood.")
    
    # Create a form with logical grouping of inputs
    with st.form("prediction_form"):
        st.subheader("Policy Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            policy_number = st.number_input("Policy Number", min_value=10000, max_value=99999, value=12345, step=1)
        with col2:
            base_policy = st.selectbox("Base Policy", base_policy_categories)
        with col3:
            year = st.selectbox("Policy Year", year_categories)
        
        st.subheader("Claim Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            month_claimed = st.selectbox("Month Claimed", month_categories)
        with col2:
            week_of_month_claimed = st.selectbox("Week of Month Claimed", week_of_month_categories)
        with col3:
            day_of_week_claimed = st.selectbox("Day of Week Claimed", day_of_week_categories)
        
        st.subheader("Accident Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            month = st.selectbox("Accident Month", month_categories)
        with col2:
            week_of_month = st.selectbox("Accident Week of Month", week_of_month_categories)
        with col3:
            day_of_week = st.selectbox("Accident Day of Week", day_of_week_categories)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            accident_area = st.selectbox("Accident Area", accident_area_categories)
        with col2:
            fault = st.selectbox("At Fault", at_fault_categories)
        with col3:
            days_policy_accident = st.number_input("Days: Policy to Accident", min_value=0, max_value=3650, step=1, value=0)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            days_policy_claim = st.number_input("Days: Policy to Claim", min_value=0, max_value=3650, step=1, value=0)
        with col2:
            police_report_filed = st.selectbox("Police Report Filed", yes_no_categories)
        with col3:
            witness_present = st.selectbox("Witness Present", yes_no_categories)
        
        st.subheader("Vehicle Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            make = st.selectbox("Vehicle Make", vehicle_make_categories)
        with col2:
            vehicle_category = st.selectbox("Vehicle Category", vehicle_category_categories)
        with col3:
            vehicle_price = st.number_input("Vehicle Price", min_value=0, step=1, value=10000)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            age_of_vehicle = st.selectbox("Age of Vehicle", age_of_vehicle_categories)
        with col2:
            deductible = st.selectbox("Deductible", deductible_categories)
        with col3:
            number_of_cars = st.number_input("Number of Cars", min_value=0, step=1, value=1)
        
        st.subheader("Driver Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Driver Age", min_value=16, max_value=100, value=35)
        with col2:
            age_of_policy_holder = st.number_input("Age of Policy Holder", min_value=16, max_value=100)
        with col3:
            driver_rating = st.selectbox("Driver Rating", driver_rating_categories)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            sex = st.selectbox("Sex", sex_categories)
        with col2:
            marital_status = st.selectbox("Marital Status", marital_status_categories)
        with col3:
            past_number_of_claims = st.number_input("Past Number of Claims", min_value=0, value=0, step=1)
        
        st.subheader("Additional Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            rep_number = st.number_input("Representative Number", min_value=1, max_value=16, value=7, step=1)
        with col2:
            agent_type = st.selectbox("Agent Type", agent_type_categories)
        with col3:
            number_of_supplements = st.number_input("Number of Supplements", min_value=0, value=0)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            address_change_claim = st.selectbox("Address Change - Claim", address_change_claim_categories)
        with col2:
            policy_type = st.selectbox("Policy Type", policy_type_categories)
        
        submitted = st.form_submit_button("Predict Fraud Likelihood")

    if submitted:
        # Create a DataFrame with the input data in the correct order
        input_data = pd.DataFrame({
            'Month': [month],
            'WeekOfMonth': [week_of_month],
            'DayOfWeek': [day_of_week],
            'Make': [make],
            'AccidentArea': [accident_area],
            'DayOfWeekClaimed': [day_of_week_claimed],
            'MonthClaimed': [month_claimed],
            'WeekOfMonthClaimed': [week_of_month_claimed],
            'Sex': [sex],
            'MaritalStatus': [marital_status],
            'Age': [age],
            'Fault': [fault],
            'PolicyType': [policy_type],
            'VehicleCategory': [vehicle_category],
            'VehiclePrice': [vehicle_price],
            'PolicyNumber': [policy_number],
            'RepNumber': [rep_number],
            'Deductible': [deductible],
            'DriverRating': [driver_rating],
            'Days:Policy-Accident': [days_policy_accident],
            'Days:Policy-Claim': [days_policy_claim],
            'PastNumberOfClaims': [past_number_of_claims],
            'AgeOfVehicle': [age_of_vehicle],
            'AgeOfPolicyHolder': [age_of_policy_holder],
            'PoliceReportFiled': [police_report_filed],
            'WitnessPresent': [witness_present],
            'AgentType': [agent_type],
            'NumberOfSuppliments': [number_of_supplements],
            'AddressChange-Claim': [address_change_claim],
            'NumberOfCars': [number_of_cars],
            'Year': [year],
            'BasePolicy': [base_policy]
        })
        
        # Display the collected data
        st.subheader("Collected Claim Information")
        st.dataframe(input_data)
        
        # Process and make prediction
        result = process_and_predict(input_data)
        st.write(result)

        if result['success']:
            # Display prediction results
            st.subheader("Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Fraud Probability", f"{result['probability']:.2%}")
            with col2:
                st.metric("Optimal Threshold", f"{result['threshold']:.3f}")
            with col3:
                status = "FRAUD" if result['prediction'] == 1 else "LEGITIMATE"
                color = "red" if result['prediction'] == 1 else "green"
                st.metric("Prediction", status)
            
            # Display probability gauge
            fig, ax = plt.subplots(figsize=(8, 2))
            ax.barh([0], [1], color='lightgray', alpha=0.3)
            ax.barh([0], [result['probability']], color=color)
            ax.axvline(x=result['threshold'], color='black', linestyle='--', linewidth=2)
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_title("Fraud Probability Score")
            ax.text(result['threshold']+0.01, 0.2, f'Threshold: {result["threshold"]:.3f}', 
                    verticalalignment='center')
            st.pyplot(fig)
            
            # Display risk level
            if result['probability'] < result['threshold'] - 0.1:
                st.success("LOW RISK: This claim is unlikely to be fraudulent")
            elif result['probability'] < result['threshold']:
                st.warning("MODERATE RISK: This claim requires additional review")
            else:
                st.error("HIGH RISK: This claim is likely fraudulent")
            
            # Display top influencing factors if available
            if result['top_features']:
                st.subheader("Top Influencing Factors")
                factors_df = pd.DataFrame(
                    result['top_features'], 
                    columns=['Feature', 'Importance']
                )
                st.dataframe(factors_df)
            
        else:
            st.error(f"Error making prediction: {result['error']}")
        

        # if fraud_probability > 0.7:
        #     st.error(f"🚨 High Fraud Risk Detected! (Probability: {fraud_probability:.2%})")
        #     st.write("This claim has been flagged for manual review.")
        # elif fraud_probability > 0.4:
        #     st.warning(f"⚠️ Moderate Fraud Risk Detected (Probability: {fraud_probability:.2%})")
        #     st.write("This claim may require additional verification.")
        # else:
        #     st.success(f"✅ Low Fraud Risk (Probability: {fraud_probability:.2%})")
        #     st.write("This claim appears to be legitimate.")

# ---------------------------
# TAB 2 - MODEL PERFORMANCE
# ---------------------------
with tab2:
    st.header("Model Performance")
    st.write("Below are performance metrics for the fraud detection model:")

    display_model_performance()




    # # Placeholder metrics
    # col1, col2, col3 = st.columns(3)
    # with col1:
    #     st.metric("Accuracy", "0.91")
    # with col2:
    #     st.metric("Precision", "0.87")
    # with col3:
    #     st.metric("Recall", "0.82")

    # st.subheader("Confusion Matrix")
    # #st.image("placeholder_confusion_matrix.png")  # Replace with matplotlib/seaborn plot

    # st.subheader("ROC Curve")
    # #st.image("placeholder_roc_curve.png")  # Replace with ROC curve plot


