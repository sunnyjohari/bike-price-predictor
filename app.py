import streamlit as st
import pandas as pd
from src.model_utils import load_model

MODEL_PATH = "models/bike_price_model.pkl"
model = load_model(MODEL_PATH)

st.title("🏍️ Bike Selling Price Predictor")

st.write("Enter the bike specs to estimate selling price")

bike_name = st.text_input("Bike Name (e.g., 'TVS Star City Plus')")
brand = st.text_input("Brand (e.g., 'TVS', 'Royal Enfield')")
city = st.text_input("City (e.g., 'Delhi')")
owner = st.selectbox("Owner Type", ["First Owner", "Second Owner", "Third Owner"])

kms_driven = st.number_input("KMs Driven", 0, 300000, 15000)
age = st.number_input("Age (years)", 0, 30, 3)
power = st.number_input("Engine Power (cc)", 50, 2000, 110)

if st.button("Predict Price"):
    input_df = pd.DataFrame(
        [[bike_name, city, kms_driven, owner, age, power, brand]],
        columns=["bike_name", "city", "kms_driven", "owner", "age", "power", "brand"]
    )

    price = model.predict(input_df)[0]
    st.success(f"Estimated Price: ₹ {price:,.2f}")
