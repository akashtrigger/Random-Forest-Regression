import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Predict house price using **Random Forest Regression**")

# -----------------------------------
# LOAD MODEL
# -----------------------------------
@st.cache_resource
def load_model():
    return joblib.load("random_forest_regression_model.pkl")

try:
    model = load_model()
    st.success("✅ Model loaded successfully")
except:
    st.error("❌ Model file not found. Keep .pkl file in same folder.")
    st.stop()

# -----------------------------------
# USER INPUTS
# -----------------------------------
st.sidebar.header("🏡 House Details")

area = st.sidebar.number_input("Area (sqft)", 500, 5000, 2000)
bedrooms = st.sidebar.number_input("Bedrooms", 1, 6, 3)
bathrooms = st.sidebar.number_input("Bathrooms", 1, 5, 2)
age = st.sidebar.number_input("Age of House (years)", 0, 50, 5)
distance = st.sidebar.number_input("Distance to City (km)", 1, 50, 10)
parking = st.sidebar.number_input("Parking Slots", 0, 3, 1)

# -----------------------------------
# PREDICTION
# -----------------------------------
if st.button("🔮 Predict House Price"):
    input_data = [[
        area,
        bedrooms,
        bathrooms,
        age,
        distance,
        parking
    ]]

    prediction = model.predict(input_data)[0]

    st.success(f"💰 Estimated House Price: ₹ {prediction:,.2f}")

# -----------------------------------
# # OPTIONAL: TEST CSV FILE
# # -----------------------------------
# # st.markdown("---")
# # st.subheader("📂 Test using CSV file")

# # uploaded_file = st.file_uploader(
# #     "Upload CSV file",
# #     type=["csv"]
# # )

# if uploaded_file is not None:
#     test_df = pd.read_csv(r"C:\Users\akash\Desktop\Random Forest regression\Dataset\random_forest_regression_dataset.csv")
#     st.dataframe(test_df.head())

#     if st.button("📊 Predict from CSV"):
#         test_df["Predicted_House_Price"] = model.predict(test_df)
#         st.dataframe(test_df)

#         csv = test_df.to_csv(index=False).encode("utf-8")
#         st.download_button(
#             "⬇️ Download Results",
#             csv,
#             "house_price_predictions.csv",
#             "text/csv"
#         )
