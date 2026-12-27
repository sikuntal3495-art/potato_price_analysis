import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from pathlib import Path
import os


st.set_page_config(
    page_title="AgriSense Smart Agricultural Market Intelligence & Price Forecasting System",
    page_icon="🌾",
    layout="wide"
)

st.title("AgriSense Smart Agricultural Market Intelligence & Price Forecasting System")
st.write("AgriSense Smart Agricultural Market Intelligence & Price Forecasting System using deep learning lstm model.")
st.divider()

@st.cache_resource
def load_prediction():
    model=load_model("potato_model.keras")
    scelar=joblib.load("min_scale.pkl")
    scelar2=joblib.load("y_scale.pkl")
    return model , scelar, scelar2

try:
    if not os.path.exists("potato_model.keras"):
        st.error("keras model would not be loaded succesfully")
        st.stop()
    if not os.path.exists("min_scale.pkl") :
        st.error("scaler model not loaded succesfully")
        st.stop()

    if not os.path.exists("y_scale.pkl")  :
        st.error("not loaded model succesfully")   
        st.stop()  

    with st.spinner("loading lstm model...."):
        model, scaler,scaler2=load_prediction()
        st.success("lstm model succesfully")    


except Exception as e:
    st.error("model loading error"+str(e))
    st.stop()


commodity_name=st.text_input(
    "enter your commodity name (only potato)"
)            

option=st.radio(
    "select your option",
    ["input manual data", "csv form"]
)

observation=[]
if option=="input manual data":
    st.subheader("enter your commodity ditails")
    for i in range(8):
        st.write(f"observation{i+1}")
        col1,col2,col3=st.columns(3)
        with col1:
            min_price=st.number_input(
                "minimum price",
                min_value=0.0,
                key=f"min_price{i}"
            )

        with col2:
            max_price=st.number_input(
                "maximum price",
                min_value=0.0,
                key=f"maximum_value{i}"
            )

        with col3:
            modal_price=st.number_input(
                "modal price",
                min_value=0.0,
                key=f"modal{i}"
            )

        observation.append([
            min_price,
            max_price,
            modal_price
        ])


else:

    st.subheader("CSV File")

    uploaded_file = st.file_uploader(
        "Upload CSV Data",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        st.write("Uploaded Dataset")
        st.dataframe(data)

        required_col = [
            "min_price",
            "max_price",
            "modal_price"
        ]

        if all(col in data.columns for col in required_col):

            data = data[required_col].apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            if len(data) >= 8:

                observation = data.tail(8).values.tolist()

                st.success("8 valid observations")

            else:
                st.error("Minimum 8 observations required!")

        else:
            st.error("Required columns missing!")


if st.button(
    "Prediction Price",
    use_container_width=True
):

    if commodity_name.lower().strip() != "potato":

        st.error("Only Potato prediction is supported!")

    elif len(observation) != 8:

        st.error("Please provide 8 observations!")

    else:

        observation = np.array(
            observation,
            dtype=float
        )

        if not np.isfinite(observation).all():

            st.error("Invalid input values!")

        else:

            # Feature Scaling

            observation = scaler.transform(
                observation
            )

            # Reshape

            observation = observation.reshape(
                1, 8, 3
            )

            # Prediction

            with st.spinner("Predicting potato price..."):

                pred = model.predict(observation)

                # Original Price

                pred = scaler2.inverse_transform(pred)

            st.success("Prediction Completed!")

            st.metric(
                label="Predicted Potato Modal Price",
                value=f"₹ {pred[0][0]:.2f}"
            )
