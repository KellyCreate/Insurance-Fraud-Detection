import numpy as np
import pandas as pd
import joblib
import streamlit as st

#insurance = get_dataset()

month_categories = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
base_policy_categories = ["All Perils", "Collision", "Liability"]
year_categories = [1994, 1995, 1996]
week_of_month_categories = [1,2,3,4,5]
day_of_week_categories =  ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
accident_area_categories = ["Urban", "Rural"]
at_fault_categories = ["Policy Holder", "Third Party"]
yes_no_categories = ["Yes", "No"]
vehicle_make_categories = ["Pontiac", "Toyota", "Honda", "Mazda", "Chevrolet", "Accura", "Ford", "VW", 
                 "Dodge", "Saab", "Mercury", "Saturn", "Nisson", "BMW", "Jaguar", "Porche", 
                 "Mecedes", "Ferrari", "Lexus", "Other"]
vehicle_category_categories = ["Sedan", "Sport", "Utility"]
age_of_vehicle_categories = ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"]
deductible_categories = [300,400,500,700]
driver_rating_categories = [1,2,3,4]
sex_categories = ["Male", "Female"]
marital_status_categories = ["Single", "Married", "Divorced", "Widow"]
agent_type_categories = ["External", "Internal"]
address_change_claim_categories = ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"]
policy_type_categories = ["Sedan - All Perils", "Sedan - Liability", "Sedan - Collision",
                "Sport - All Perils", "Sport - Liability", "Sport - Collision",
                "Utility - All Perils", "Utility - Liability", "Utility - Collision"]

def convert_days_policy_accident_categories(number):
    if number <= 7:
        return "1 to 7"
    elif number <= 15:
        return "8 to 15"
    elif number <= 30:
        return "15 to 30"
    else:
        return "more than 30"

def convert_days_policy_claim(number):
    if number <= 15:
        return "8 to 156"
    elif number <= 30:
        return "15 to 30"
    else:
        return "more than 30"
    
def convert_vehicle_price(number):
    if number < 20000:
        return "less than 20,000"
    elif number < 30000:
        return "20,000 to 29,000"
    elif number < 40000:
        return "30,000 to 39,000"
    elif number < 60000:
        return "40,000 to 59,000"
    elif number < 69000:
        return "60,000 to 69,000"
    else:
        return "more than 69,000"

def convert_number_of_cars(number):
    if number <= 1:
        return "1 vehicle"
    elif number <= 2:
        return "2 vehicles"
    elif number <= 4:
        return "3 to 4"
    elif number <= 8:
        return "5 to 8"
    else:
        return "more than 8"

def convert_age_of_policy_holder(number):
    if number <= 17:
        return "16 to 17"
    elif number <= 20:
        return "18 to 20"
    elif number <= 25:
        return "21 to 25"
    elif number <= 30:
        return "26 to 30"
    elif number <= 35:
        return "31 to 35"
    elif number <= 40:
        return "36 to 40"
    elif number <= 50:
        return "41 to 50"
    elif number <= 65:
        return "51 to 65"
    else:
        return "over 65"

def convert_past_number_of_claims(number):
    if number == 0:
        return "none"
    elif number <= 1:
        return "1"
    elif number <= 4:
        return "2 to 4"
    else:
        "more than 4"

def engineer_fraud_features(df):
    """
    Create engineered features specifically for fraud detection
    """

    df_eng = df.copy()

    # 1. Time-based features
    # Convert month names to numerical values
    month_map = {'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                 'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}
    
    df_eng['Month_num'] = df_eng['Month'].map(month_map)
    df_eng['MonthClaimed_num'] = df_eng['MonthClaimed'].map(month_map)
    
    # Calculate time between accident and claim
    df_eng['DaysToClaim'] = (df_eng['MonthClaimed_num'] - df_eng['Month_num']) * 30 + \
                           (df_eng['WeekOfMonthClaimed'].astype(int) - df_eng['WeekOfMonth'].astype(int)) * 7
    
    # Flag for claims filed much later than accident
    df_eng['DelayedClaim'] = (df_eng['DaysToClaim'] > 60).astype(int)
    
    # 2. Day of week patterns
    # Convert day of week to numerical (Monday=0, Sunday=6)
    day_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 
               'Friday': 4, 'Saturday': 5, 'Sunday': 6}
    
    df_eng['DayOfWeek_num'] = df_eng['DayOfWeek'].map(day_map)
    df_eng['DayOfWeekClaimed_num'] = df_eng['DayOfWeekClaimed'].map(day_map)
    
    # Flag for weekend accidents (might be more suspicious)
    df_eng['WeekendAccident'] = ((df_eng['DayOfWeek'] == 'Saturday') | 
                                (df_eng['DayOfWeek'] == 'Sunday')).astype(int)

    # 3. Vehicle-related features
    # Create vehicle age categories
    # Ensure AgeOfVehicle is a string
    age_str = df_eng['AgeOfVehicle'].astype(str)

    # Extract numeric part safely → returns DataFrame, so take first column with [0]
    age_num = age_str.str.extract(r'(\d+)')[0]

    # Convert to numeric, coerce errors to NaN, then fill with 0
    age_num = pd.to_numeric(age_num, errors='coerce').fillna(0).astype(int)

    # Bin into categories
    df_eng['VehicleAgeCategory'] = pd.cut(
        age_num,
        bins=[-1, 0, 2, 5, 10, 100],
        labels=['new', 'very_young', 'young', 'middle_aged', 'old']
    )
    
    
    # Vehicle price as numerical
    price_map = {
        'less than 20,000': 15000,
        '20,000 to 29,000': 25000,
        '30,000 to 39,000': 35000,
        '40,000 to 59,000': 50000,
        '60,000 to 69,000': 65000,
        'more than 69,000': 80000
    }
    df_eng['VehiclePrice_num'] = df_eng['VehiclePrice'].map(price_map)

    # 4. Policy-related features
    # Policy type simplification
    df_eng['PolicyTypeCategory'] = df_eng['PolicyType'].str.split(' - ').str[0]
    df_eng['PolicyCoverage'] = df_eng['PolicyType'].str.split(' - ').str[1]
    
    # Base policy and coverage interaction
    df_eng['LuxuryCoverage'] = ((df_eng['VehiclePrice_num'] > 50000) & 
                               (df_eng['PolicyCoverage'] == 'All Perils')).astype(int)
    
    # 5. Driver-related features
    # Driver rating as numerical
    df_eng['DriverRating_num'] = df_eng['DriverRating'].astype(int)
    
    # Age groups
    age_str = df_eng["AgeOfVehicle"].astype(str)
    # Extract numeric part safely → returns DataFrame, so take first column with [0]
    age_num = age_str.str.extract(r'(\d+)')[0]

    # Convert to numeric, coerce errors to NaN, then fill with 0
    age_num = pd.to_numeric(age_num, errors='coerce').fillna(0).astype(int)


    df_eng['AgeGroup'] = pd.cut(
        age_num,
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    )
    
    # 6. Claim pattern features
    # Past claims as numerical
    claims_map = {'none': 0, '1': 1, '2 to 4': 3, 'more than 4': 5}
    df_eng['PastNumberOfClaims_num'] = df_eng['PastNumberOfClaims'].map(claims_map)
    
    # Number of supplements as numerical
    supplements_map = {'none': 0, '1 to 2': 1.5, '3 to 5': 4, 'more than 5': 6}
    df_eng['NumberOfSuppliments_num'] = df_eng['NumberOfSuppliments'].map(supplements_map)
    
    # 7. Geographic and demographic features
    # Urban vs rural encoding
    df_eng['UrbanArea'] = (df_eng['AccidentArea'] == 'Urban').astype(int)
    
    # Gender encoding
    df_eng['Male'] = (df_eng['Sex'] == 'Male').astype(int)
    
    # 8. Anomaly detection features
    # High-value claims
    claim_value_threshold = df_eng['VehiclePrice_num'].quantile(0.95)
    df_eng['HighValueClaim'] = (df_eng['VehiclePrice_num'] > claim_value_threshold).astype(int)
    
    # Unusual deductible for vehicle value
    df_eng['DeductibleRatio'] = df_eng['Deductible'].astype(int) / df_eng['VehiclePrice_num']
    
    # 9. Temporal patterns
    # Month of year cycles (sine/cosine encoding)
    df_eng['Month_sin'] = np.sin(2 * np.pi * df_eng['Month_num']/12)
    df_eng['Month_cos'] = np.cos(2 * np.pi * df_eng['Month_num']/12)
    
    # 10. Interaction features
    # Young driver with high-value vehicle
    df_eng['YoungDriverLuxuryCar'] = ((df_eng['AgeGroup'] == '18-25') & 
                                     (df_eng['VehiclePrice_num'] > 50000)).astype(int)
    
    # Multiple cars but low deductible
    df_eng['MultipleCarsLowDeductible'] = ((df_eng['NumberOfCars'] != '1 vehicle') & 
                                          (df_eng['Deductible'].astype(int) < 500)).astype(int)
    
    # 11. Frequency encoding for categorical variables
    # Frequency of make
    make_freq = df_eng['Make'].value_counts(normalize=True)
    df_eng['MakeFrequency'] = df_eng['Make'].map(make_freq)
    
    # Frequency of policy type
    policy_freq = df_eng['PolicyType'].value_counts(normalize=True)
    df_eng['PolicyTypeFrequency'] = df_eng['PolicyType'].map(policy_freq)
    
    # 12. Rare category flags
    # Flag for rare makes
    rare_makes = make_freq[make_freq < 0.01].index
    df_eng['RareMake'] = df_eng['Make'].isin(rare_makes).astype(int)
    
    # Flag for rare vehicle categories
    rare_vehicles = df_eng['VehicleCategory'].value_counts()[df_eng['VehicleCategory'].value_counts() < 500].index
    df_eng['RareVehicleCategory'] = df_eng['VehicleCategory'].isin(rare_vehicles).astype(int)
    
    # Age groups
    df_eng['DriverAgeGroup'] = pd.cut(
        df_eng["Age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
    )
    
    # Young driver flag
    df_eng['YoungDriver'] = (df_eng["Age"] < 25).astype(int)
    
    # Senior driver flag
    df_eng['SeniorDriver'] = (df_eng["Age"] > 65).astype(int)
    
    # Experience (if you have license issue date, but using age as proxy)
    df_eng['DriverExperience'] = np.maximum(df_eng["Age"] - 18, 0)
    
    # Risk age groups (teenagers and seniors might be higher risk)
    df_eng['HighRiskAge'] = ((df_eng["Age"] < 21) | 
                            (df_eng["Age"] > 75)).astype(int)
    
    return df_eng


def process_and_predict(input_data):
    """
    Process user input data and make a fraud prediction using the saved model.
    
    Parameters:
    input_data: DataFrame with user input data
    
    Returns:
    Dictionary with prediction results
    """
    try:
        # Load the saved model
        model_data = joblib.load('models/unsupervised/fraud_detection_model.pkl')
        model = model_data['model']
        optimal_threshold = model_data['optimal_threshold']
        
        # Create a copy of the input data to avoid modifying the original
        processed_data = input_data.copy()
        
        # Apply the same transformations used during training
        # Convert numerical values to categorical ranges
        processed_data['Days:Policy-Accident'] = processed_data['Days:Policy-Accident'].apply(
            convert_days_policy_accident_categories
        )
        processed_data['Days:Policy-Claim'] = processed_data['Days:Policy-Claim'].apply(
            convert_days_policy_claim
        )
        processed_data['VehiclePrice'] = processed_data['VehiclePrice'].apply(
            convert_vehicle_price
        )
        processed_data['NumberOfCars'] = processed_data['NumberOfCars'].apply(
            convert_number_of_cars
        )
        processed_data['AgeOfPolicyHolder'] = processed_data['AgeOfPolicyHolder'].apply(
            convert_age_of_policy_holder
        )
        processed_data['PastNumberOfClaims'] = processed_data['PastNumberOfClaims'].apply(
            convert_past_number_of_claims
        )

        processed_data = engineer_fraud_features(processed_data)
        
        # Make prediction using the model pipeline
        # The pipeline will handle all preprocessing (encoding, scaling, etc.)
        probability = model.predict_proba(processed_data)[0, 1]
        prediction = 1 if probability >= optimal_threshold else 0
        
        # Get feature importance if available (for XGBoost models)
        try:
            feature_importances = model.named_steps['model'].feature_importances_
             
            # Get the preprocessing step to extract feature names after encoding
            preprocessor = model.named_steps["preprocessing"]

            # Get feature names after all preprocessing transformations
            # This handles one-hot encoding and any other transformations

            feature_names = preprocessor.get_feature_names_out()

            # Check if we have feature selection in the pipeline
            if 'feature_selection' in model.named_steps:
                selector = model.named_steps['feature_selection']
                # Get which features were selected
                selected_mask = selector.get_support()
                # Filter feature names to only include selected features
                feature_names = feature_names[selected_mask]

            # Now verify that lengths match
            if len(feature_importances) != len(feature_names):
                raise ValueError(
                    f"Feature name length ({len(feature_names)}) doesn't match "
                    f"importance array length ({len(feature_importances)})"
                )
            
            # Get top 5 most important features
            top_features_idx = np.argsort(feature_importances)[-5:][::-1]
            top_features = [
                (feature_names[i], feature_importances[i]) 
                for i in top_features_idx
            ]

        except Exception as e:
            print(e)
            top_features = []
        
        return {
            'probability': probability,
            'prediction': prediction,
            'threshold': optimal_threshold,
            'top_features': top_features,
            'success': True
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }



