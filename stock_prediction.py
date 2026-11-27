
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


FEATURES = [
    "Previous_Close",
    "Moving_Average_5",
    "Moving_Average_10",
    "Previous_Volume",
    "Daily_Change"
]


def get_stock_data(symbol):

    data = yf.download(
        symbol,
        period="5y",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("No stock data found. Check the symbol.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()

    data = data[
        ["Date", "Open", "High", "Low", "Close", "Volume"]
    ]

    data = data.dropna().reset_index(drop=True)

    if len(data) < 30:
        raise ValueError("Not enough historical data.")

    return data


def prepare_features(data):

    df = data.copy()

    close = df["Close"]
    volume = df["Volume"]

    df["Previous_Close"] = close.shift(1)

    df["Moving_Average_5"] = (
        close.shift(1).rolling(window=5).mean()
    )

    df["Moving_Average_10"] = (
        close.shift(1).rolling(window=10).mean()
    )

    df["Previous_Volume"] = volume.shift(1)

    df["Daily_Change"] = close.shift(1).diff()

    df = df.dropna().reset_index(drop=True)

    X = df[FEATURES]
    y = df["Close"]

    return df, X, y


def train_model(data):

    df, X, y = prepare_features(data)

    split = int(len(X) * 0.8)

    if split < 10 or len(X) - split < 2:
        raise ValueError("Not enough data to train and test.")

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    linear_model = LinearRegression()

    forest_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    linear_model.fit(X_train, y_train)
    forest_model.fit(X_train, y_train)

    linear_predictions = linear_model.predict(X_test)
    forest_predictions = forest_model.predict(X_test)

    results = {
        "Linear Regression": {
            "MAE": mean_absolute_error(
                y_test, linear_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, linear_predictions)
            ),
            "R2 Score": r2_score(y_test, linear_predictions)
        },

        "Random Forest": {
            "MAE": mean_absolute_error(
                y_test, forest_predictions
            ),
            "RMSE": np.sqrt(
                mean_squared_error(y_test, forest_predictions)
            ),
            "R2 Score": r2_score(y_test, forest_predictions)
        }
    }

    return (
        linear_model,
        forest_model,
        results,
        X_test,
        y_test,
        linear_predictions
    )


def predict_next_day(model, data):

    close = data["Close"]
    volume = data["Volume"]

    latest_features = pd.DataFrame([{
        "Previous_Close": close.iloc[-1],

        "Moving_Average_5": close.tail(5).mean(),

        "Moving_Average_10": close.tail(10).mean(),

        "Previous_Volume": volume.iloc[-1],

        "Daily_Change": close.iloc[-1] - close.iloc[-2]
    }])

    latest_features = latest_features[FEATURES]

    prediction = model.predict(latest_features)

    return float(prediction[0])
