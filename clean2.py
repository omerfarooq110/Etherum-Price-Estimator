import pandas as pd

# Load your CSV
csv_path = "sample data/eth_07-08-15_28-06-24.csv"
df = pd.read_csv(csv_path)

# Convert Start/End to Date if needed
if 'Start' in df.columns:
    df['Date'] = pd.to_datetime(df['Start'])
    df.drop(columns=['Start', 'End'], inplace=True, errors='ignore')
elif 'Date' in df.columns:
    df['Date'] = pd.to_datetime(df['Date'])

# Standardize column names
df.columns = [col.strip() for col in df.columns]

# Drop any column that resembles "Market Cap"
for col in df.columns:
    if 'market cap' in col.lower():
        df.drop(columns=[col], inplace=True)

# Drop rows where "Market Cap" is found in any cell
df = df[~df.apply(lambda row: row.astype(str).str.contains("market cap", case=False)).any(axis=1)]

# Drop any rows missing required Binance-compatible columns
binance_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
df = df.dropna(subset=binance_cols)

# Remove commas and convert to float
for col in binance_cols:
    df[col] = df[col].astype(str).str.replace(",", "").astype(float)

# Sort by date
df = df.sort_values("Date").reset_index(drop=True)

# Save cleaned version
df.to_csv(csv_path, index=False)
print("✅ Cleaned and saved:", csv_path)
