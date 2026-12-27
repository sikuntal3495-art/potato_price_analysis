import pandas as pd
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
data = pd.read_csv("potato_price_synthetic.csv")


data["date"] = pd.to_datetime(data["date"])

print(data.isnull().sum())
print(data.shape)


# Select Potato

data = data[
    data["commodity"].str.lower() == "potato"
].copy()


# Convert Price into Numeric

cols = ["min_price", "max_price", "modal_price"]

for col in cols:

    data[col] = pd.to_numeric(
        data[col],
        errors="coerce"
    )

data.dropna(subset=cols, inplace=True)


# Sort Date

data = data.sort_values(by="date")


data = data.groupby("date")[cols].mean().reset_index()

print(data.head())
print("Total observations:", len(data))
print("Unique Dates:", data["date"].nunique())


# Features

num_cols = ["min_price", "max_price", "modal_price"]

values = data[num_cols].values


# Create X and Y

X = []
Y = []

time_step = 8

for i in range(time_step, len(values)):

    X.append(values[i-time_step:i])

    Y.append(values[i][2])


X = np.array(X)
Y = np.array(Y)

print("X Shape:", X.shape)
print("Y Shape:", Y.shape)


# Train Test Split

split = int(len(X) * 0.80)

X_train = X[:split]
X_test = X[split:]

y_train = Y[:split]
y_test = Y[split:]


# Feature Scaling

min_scale = MinMaxScaler()

X_train = min_scale.fit_transform(
    X_train.reshape(-1, 3)
).reshape(X_train.shape)

X_test = min_scale.transform(
    X_test.reshape(-1, 3)
).reshape(X_test.shape)



y_scale = MinMaxScaler()

y_train = y_scale.fit_transform(
    y_train.reshape(-1, 1)
)

y_test = y_scale.transform(
    y_test.reshape(-1, 1)
)



lstm_model = Sequential()

lstm_model.add(Input(shape=[8, 3]))

lstm_model.add(LSTM(64))

lstm_model.add(Dense(1))

lstm_model.compile(
    optimizer="adam",
    loss="mse"
)

lstm_model.summary()


history = lstm_model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.10,
    shuffle=False
)



pred = lstm_model.predict(X_test)


pred_org = y_scale.inverse_transform(pred)

y_original = y_scale.inverse_transform(y_test)


print("Predicted Values:")
print(pred_org[:10])

print("Actual Values:")
print(y_original[:10])



mae = mean_absolute_error(y_original, pred_org)

mse = mean_squared_error(y_original, pred_org)

r2 = r2_score(y_original, pred_org)


print("MAE =", mae)

print("MSE =", mse)

print("R2 Score =", r2)

lstm_model.save("potato_model.keras")
joblib.dump(min_scale, "min_scale.pkl")
joblib.dump(y_scale, "y_scale.pkl")