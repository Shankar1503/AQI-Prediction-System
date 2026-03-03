import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle
import os

data = {
    'PM2.5': [30, 60, 90, 150, 250],
    'PM10': [50, 100, 150, 250, 400],
    'NO2': [20, 40, 60, 80, 120],
    'AQI': [50, 100, 150, 250, 400]
}

df = pd.DataFrame(data)

X = df[['PM2.5', 'PM10', 'NO2']]
y = df['AQI']

model = LinearRegression()
model.fit(X, y)

os.makedirs("model", exist_ok=True)

with open("model/aqi_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("AQI model trained and saved successfully")