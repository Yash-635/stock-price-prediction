import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_stock_data(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    try:
        stock = yf.Ticker(symbol)
        df = stock.history(start=start_date, end=end_date)
        return df
    except Exception as e:
        logger.error(f"Error fetching stock data: {e}")
        raise

def prepare_data(data: pd.DataFrame, lookback_days: int) -> tuple:
    feature_columns = ['Close', 'MA50', 'MA200', 'Daily_Return', 'Volatility']
    available_features = [col for col in feature_columns if col in data.columns]
    feature_data = data[available_features].values

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(feature_data)

    X, y = [], []
    for i in range(lookback_days, len(scaled_data)):
        X.append(scaled_data[i-lookback_days:i])
        y.append(scaled_data[i, 0])  # Predict Close

    return np.array(X), np.array(y), scaler

def create_lstm_model(input_shape: tuple) -> Sequential:
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model: Sequential, X: np.ndarray, y: np.ndarray, epochs: int = 100,
                batch_size: int = 32, validation_split: float = 0.2) -> None:
    X = X.reshape((X.shape[0], X.shape[1], X.shape[2] if len(X.shape) > 2 else 1))
    model.fit(X, y, epochs=epochs, batch_size=batch_size,
              validation_split=validation_split, verbose=1)

def make_predictions(model: Sequential, X: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2] if len(X.shape) > 2 else 1))
    predictions = model.predict(X_reshaped)
    # Inverse transform only the Close price (first feature)
    dummy = np.zeros((len(predictions), scaler.n_features_in_))
    dummy[:, 0] = predictions[:, 0]
    return scaler.inverse_transform(dummy)[:, 0].reshape(-1, 1)

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, title: str = "Stock Price Prediction") -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual')
    plt.plot(y_pred, label='Predicted')
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Stock Price')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    symbol = input("Enter stock symbol (e.g., AAPL): ").upper()
    start_date = input("Enter start date (YYYY-MM-DD): ")
    end_date = input("Enter end date (YYYY-MM-DD): ")
    lookback_days = 60
    epochs = 50

    data = fetch_stock_data(symbol, start_date, end_date)

    if data.empty:
        print("Invalid ticker or no data available.")
        return

    # Add technical indicators
    data['MA50'] = data['Close'].rolling(window=50).mean()
    data['MA200'] = data['Close'].rolling(window=200).mean()
    data['Daily_Return'] = data['Close'].pct_change()
    data['Volatility'] = data['Daily_Return'].rolling(window=20).std()

    # Data visualization
    plt.figure(figsize=(12,6))
    plt.plot(data['Close'])
    plt.title(f"{symbol} Stock Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.show()

    plt.figure(figsize=(12,6))
    plt.plot(data['Close'], label="Close Price")
    plt.plot(data['MA50'], label="50 Day MA")
    plt.plot(data['MA200'], label="200 Day MA")
    plt.title(f"{symbol} Moving Averages")
    plt.legend()
    plt.show()

    # Drop NaN rows
    data = data.dropna()

    X, y, scaler = prepare_data(data, lookback_days)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    n_features = X.shape[2]
    model = create_lstm_model((lookback_days, n_features))
    train_model(model, X_train, y_train, epochs=epochs)

    y_pred_unscaled = make_predictions(model, X_test, scaler)
    y_test_unscaled = scaler.inverse_transform(np.column_stack((y_test, np.zeros((len(y_test), scaler.n_features_in_ - 1)))))[:, 0].reshape(-1, 1)

    metrics = evaluate_model(y_test_unscaled, y_pred_unscaled)
    print(f"\nModel Performance Metrics for {symbol}:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    plot_predictions(y_test_unscaled, y_pred_unscaled, f"{symbol} Stock Price Prediction")

    # Save predictions
    results = pd.DataFrame({
        "Actual": y_test_unscaled.flatten(),
        "Predicted": y_pred_unscaled.flatten()
    })
    results.to_csv(f"{symbol}_predictions.csv", index=False)
    print(f"Predictions saved to {symbol}_predictions.csv")

main()