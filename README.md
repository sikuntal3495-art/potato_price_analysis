# 🌾 AgriSense – Smart Agricultural Market Intelligence & Price Forecasting System

## 📌 Project Overview

AgriSense is a machine learning and deep learning-based agricultural market price forecasting system designed to predict the future modal price of agricultural commodities using historical market price observations.

The project uses a Long Short-Term Memory (LSTM) neural network to analyze historical price patterns and forecast the next observation's modal price.

The application is developed using Python and Streamlit, providing a simple and interactive interface for users.

## 🎯 Objectives

- Forecast agricultural commodity prices using historical data.
- Analyze minimum, maximum, and modal price patterns.
- Apply LSTM for time-series forecasting.
- Provide an interactive prediction interface.
- Allow users to enter data manually or upload a CSV file.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- TensorFlow / Keras
- Scikit-learn
- Streamlit
- Joblib

## 🧠 Model Architecture

The project uses an LSTM-based neural network.

**Model Structure:**
- Input Layer: 8 previous observations
- LSTM Layer: 64 units
- Dense Layer: 1 output
- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)
- Epochs: 50

## 📊 Input Features

The model uses three historical price features:

1. Minimum Price
2. Maximum Price
3. Modal Price

It takes the previous 8 observations as input to predict the next observation's modal price.

## ⚙️ Application Features

- Commodity selection
- Manual data input
- CSV file upload
- LSTM-based price prediction
- Interactive Streamlit interface

## 📁 Project Structure

```text
AgriSense/
│
├── app.py
├── potato_model.keras
