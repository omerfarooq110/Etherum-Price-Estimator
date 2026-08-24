import requests
import pandas as pd
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def update_csv_with_latest(df, filepath):
    today = datetime.utcnow().date()
    end_date = today - timedelta(days=1)  # stop current day-1
    last_date = pd.to_datetime(df['Date'].iloc[-1]).date()
    current = last_date + timedelta(days=1)

    if current > end_date:
        print("No Data Found to Update")
        return df

    print(f"Fetching data from {current} to {end_date}...")
    start_time = int(datetime.combine(current, datetime.min.time()).timestamp() * 1000)
    end_time = int(datetime.combine(end_date + timedelta(days=1), datetime.min.time()).timestamp() * 1000) - 1

    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": "ETHUSDT",
        "interval": "1d",
        "startTime": start_time,
        "endTime": end_time,
        "limit": 1000 # Binance supports up to 1000 days in one call
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 200 and response.json():
            data = response.json()
            new_rows = []
            for k in data:
                date = datetime.utcfromtimestamp(k[0] / 1000)
                new_rows.append({
                    "Date": date,
                    "Open": float(k[1]),
                    "High": float(k[2]),
                    "Low": float(k[3]),
                    "Close": float(k[4]),
                    "Volume": float(k[5])
                })
            
            new_data = pd.DataFrame(new_rows)
            df = pd.concat([df, new_data], ignore_index=True)
            df.to_csv(filepath, index=False)
            print(f"Success: {len(new_rows)} new days added.")
        else:
            print("No Data Found or API Error")
    except requests.exceptions.RequestException as e:
        print(f"Error connecting to Binance API: {e}")

    return df


#indicators
def compute_indicators(df):
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_200'] = df['Close'].rolling(window=200).mean()

    def compute_rsi(series, period=14):
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = -delta.clip(upper=0).rolling(period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    df['RSI'] = compute_rsi(df['Close'])
    return df

#Train model 
def train_and_predict(df):
    df = df.copy()
    df = df.sort_values("Date").reset_index(drop=True)

    # Use all available data for training
    last_date = pd.to_datetime(df['Date']).max().date()
    prediction_date = last_date + timedelta(days=1)

    df['Target_High'] = df['High'].shift(-1)
    df['Target_Low'] = df['Low'].shift(-1)
    df.dropna(inplace=True)

    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_50', 'MA_200', 'RSI']
    X = df[features]
    y_high = df['Target_High']
    y_low = df['Target_Low']

    X_train, X_test, y_high_train, y_high_test = train_test_split(X, y_high, test_size=0.2, shuffle=False)
    _, _, y_low_train, y_low_test = train_test_split(X, y_low, test_size=0.2, shuffle=False)

    model_high = RandomForestRegressor(n_estimators=200, random_state=42)
    model_low = RandomForestRegressor(n_estimators=200, random_state=42)

    print("Training models")
    model_high.fit(X_train, y_high_train)
    model_low.fit(X_train, y_low_train)

    pred_high_test = model_high.predict(X_test)
    pred_low_test = model_low.predict(X_test)

    print("\nHigh Price Estimation:")
    print("MSE:", mean_squared_error(y_high_test, pred_high_test))
    print("R^2 Score:", r2_score(y_high_test, pred_high_test))

    print("\nLow Price Estimation:")
    print("MSE:", mean_squared_error(y_low_test, pred_low_test))
    print("R^2 Score:", r2_score(y_low_test, pred_low_test))

    # Predict for next day after the last date in CSV
    last_features = X.iloc[[-1]]
    predicted_high = model_high.predict(last_features)[0]
    predicted_low = model_low.predict(last_features)[0]

    print(f"\nEstimation for :- {prediction_date}:")
    print(f"Estimated High: {predicted_high:.2f}")
    print(f"Estimated Low : {predicted_low:.2f}")


