import numpy as np
import pandas as pd
from data_loader import get_dataset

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






