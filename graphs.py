import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('Preprocessed_Dataset.csv')

pollutants_weather = ['aqi', 'co', 'no2', 'so2', 'temp', 'humidity', 'windspeed', 'precip']
correlation_matrix = df[pollutants_weather].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlGn_r', fmt=".2f")
plt.title('Correlation Matrix: Pollutants and Weather Factors')
plt.savefig('correlation_matrix.png')

if 'month' not in df.columns:
    df['month'] = ((np.arctan2(df['month_sin'], df['month_cos']) / (2 * np.pi)) * 12).astype(int) % 12 + 1

if 'hour' not in df.columns:
    df['hour'] = ((np.arctan2(df['hour_sin'], df['hour_cos']) / (2 * np.pi)) * 24).astype(int) % 24

plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x='month', y='aqi', marker='o', estimator='mean')
plt.title('Seasonal Pollution Trend (Average AQI by Month)')
plt.xlabel('Month (1=Jan, 12=Dec)')
plt.ylabel('Average AQI')
plt.xticks(range(1, 13))
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('aqi_vs_month.png')

plt.figure(figsize=(12, 6))
sns.lineplot(data=df, x='hour', y='aqi', marker='o', color='red', estimator='mean')
plt.title('Diurnal Pollution Trend (Average AQI by Hour)')
plt.xlabel('Hour of the Day (0-23)')
plt.ylabel('Average AQI')
plt.xticks(range(0, 24))
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('aqi_vs_hour.png')

plt.show()