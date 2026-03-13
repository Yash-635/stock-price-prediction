# Advanced Stock Price Prediction Model with LSTM & Technical Indicators
![Stock Price Prediction Model](Stock_Price_Prediction_Model.png)

## Overview
This project implements a **multivariate LSTM model** for stock price prediction using **technical indicators** and historical data from Yahoo Finance. R² ~0.89 on test data.

**Key Features:**
- Multivariate input: Close, MA50/200, Daily Returns, Volatility
- Data visualization: Price trend + moving averages
- Model metrics: MSE, RMSE, MAE, R²
- Export predictions to CSV
- Interactive CLI

## Quick Start
```bash
python main.py
```
1. Enter stock symbol (e.g., `AAPL`)
2. Enter start date (e.g., `2015-01-01`)
3. Enter end date (e.g., `2024-01-01`)
4. View plots, metrics, `{SYMBOL}_predictions.csv`

## Example Output
```
Model Performance Metrics for AAPL:
MSE: 30.6741
RMSE: 5.5384
MAE: 4.3275
R2: 0.8932
Predictions saved to AAPL_predictions.csv
```

## Buy/Sell Logic
- **R² > 0.85** + **Predicted > Actual** + **Upward trend** = **BUY**
- Analyze `predictions.csv` and plots for decisions

## Dependencies
```
pip install yfinance pandas scikit-learn tensorflow matplotlib numpy
```

## Architecture
```
Raw Data → Technical Indicators → Scale → LSTM (50 units x2 + Dropout) → Predict Close → Metrics + Plots + CSV
```

## Model Performance
| Metric | AAPL Test |
|--------|-----------|
| R²     | 0.8932    |
| RMSE   | 5.54      |


**Production Ready** - Run on any ticker for accurate short-term predictions.
