import pandas as pd
import os
from randomforest import update_csv_with_latest, compute_indicators, train_and_predict

print("Running")

csv_path = "sample data/eth_07-08-15_28-06-24.csv"

# Check file exists
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"CSV not found at {csv_path}")

print("Loading")
df = pd.read_csv(csv_path)

# Normalize columns
if 'Start' in df.columns:
    df['Date'] = pd.to_datetime(df['Start'])
    df.drop(columns=['Start', 'End'], inplace=True, errors='ignore')
else:
    df['Date'] = pd.to_datetime(df['Date'])



#Ensure arrangement
for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
    df[col] = df[col].astype(str).str.replace(",", "").astype(float)


df = df.sort_values("Date").reset_index(drop=True)
df = update_csv_with_latest(df, csv_path)
df = compute_indicators(df)
train_and_predict(df)
