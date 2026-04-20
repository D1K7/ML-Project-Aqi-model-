import pandas as pd
import numpy as np

aqi_df=pd.read_csv("processed_aqi_data.csv")
weather_df=pd.read_csv("kaggel_weather_2013_to_2024.csv")
df = aqi_df.copy()

df['timestamp'] = pd.to_datetime(df['timestamp'])

df['location_lat'] = df['location_lat'] - 28
df['location_lon'] = df['location_lon'] - 77

df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['hour_ang'] = 2 * np.pi * df['hour'] / 24

df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

locations = pd.get_dummies(df['location_name'])
df = pd.concat([df, locations], axis=1)

weather_df['timestamp'] = pd.to_datetime(weather_df['DATE'])
df = pd.merge(df, weather_df, on='timestamp', how='left')

df = df.sort_values(['location_name', 'timestamp'])

target_cols = ['aqi', 'co', 'no2', 'so2']
for col in target_cols:
    for lag in [1, 2, 3, 24]:
        df[f'{col}_lag_{lag}'] = df.groupby('location_name')[col].shift(lag)
        
for col in target_cols:
    for window in [6, 24]:
        df[f'{col}_roll_{window}h'] = df.groupby('location_name')[col].transform(
            lambda x: x.rolling(window=window).mean()
        )
        
def get_peer_aqi(group):
    total_aqi = group['aqi'].sum()
    count = len(group)
    group['peer_aqi'] = (total_aqi - group['aqi']) / (count - 1)
    return group

df = df.groupby('timestamp').apply(get_peer_aqi).reset_index(drop=True)

df = df.sort_values(['location_name', 'timestamp'])
df['peer_aqi_lag_1'] = df.groupby('location_name')['peer_aqi'].shift(1)
df['peer_aqi_lag_2'] = df.groupby('location_name')['peer_aqi'].shift(2)
df['peer_aqi_roll_6h'] = df.groupby('location_name')['peer_aqi'].transform(
    lambda x: x.rolling(window=6).mean()
)

df['diff_self_peer_aqi'] = df['aqi_lag_1'] - df['peer_aqi_lag_1']
df['diff_self_peer_roll'] = df['aqi_roll_6h'] - df['peer_aqi_roll_6h']
df['peer_trend'] = df['peer_aqi'] - df['peer_aqi_lag_1']
df['ratio_co_peer'] = df['co'] / df['peer_aqi']

final_cols = [
    'location_lat', 'location_lon', 'co', 'no2', 'so2', 'aqi',
    'year', 'day_of_week', 'is_weekend', 'hour_sin', 'hour_cos',
    'month_sin', 'month_cos', 'Delhi', 'Faridabad', 'Ghaziabad',
    'Gurgaon', 'Noida', 'temp', 'humidity', 'precip', 'windspeed',
    'aqi_lag_1', 'aqi_lag_2', 'aqi_lag_3', 'aqi_lag_24', 'co_lag_1',
    'co_lag_2', 'co_lag_3', 'co_lag_24', 'no2_lag_1', 'no2_lag_2',
    'no2_lag_3', 'no2_lag_24', 'so2_lag_1', 'so2_lag_2', 'so2_lag_3',
    'so2_lag_24', 'aqi_roll_6h', 'aqi_roll_24h', 'co_roll_6h',
    'co_roll_24h', 'no2_roll_6h', 'no2_roll_24h', 'so2_roll_6h',
    'so2_roll_24h', 'peer_aqi', 'peer_aqi_lag_1', 'peer_aqi_lag_2',
    'peer_aqi_roll_6h', 'diff_self_peer_aqi', 'diff_self_peer_roll',
    'peer_trend', 'ratio_co_peer', 'hour_ang'
]

df = df.dropna(subset=['aqi_lag_24']).reset_index(drop=True)

df.to_csv("test_data.csv")


