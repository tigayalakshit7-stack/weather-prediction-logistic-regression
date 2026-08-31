import pandas as pd
import numpy as np

# Load the new dataset
df = pd.read_csv("weather_forecast_data.csv")
print("Original Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumns:", df.columns.tolist())
print("\nTarget distribution:")
print(df['Rain'].value_counts())

# Create new dataset matching project requirements
# Project needs: Temperature, Humidity, WindSpeed, Pressure, Weather

# Select relevant columns and rename
df_new = pd.DataFrame()

# Temperature - use the existing temperature column
df_new['Temperature'] = df['Temperature']

# Humidity - use existing humidity
df_new['Humidity'] = df['Humidity']

# Wind Speed - use Wind_Speed
df_new['WindSpeed'] = df['Wind_Speed']

# Pressure - use Pressure
df_new['Pressure'] = df['Pressure']

# Create Weather column based on Rain column
# Map 'rain' -> 'Rainy', 'no rain' -> based on temperature for Sunny/Cloudy
def get_weather(row):
    if row['Rain'] == 'rain':
        return 'Rainy'
    elif row['Temperature'] > 25:
        return 'Sunny'
    else:
        return 'Cloudy'

df_new['Weather'] = df.apply(get_weather, axis=1)

# Remove any rows with missing values
df_new = df_new.dropna()

print("\n✅ New dataset created!")
print(f"Shape: {df_new.shape}")
print("\nClass distribution:")
print(df_new['Weather'].value_counts())
print("\nFirst 10 rows:")
print(df_new.head(10))

# Save the converted dataset
df_new.to_csv("weather.csv", index=False)
print("\n✅ Saved as 'weather.csv'")