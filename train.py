"""
Training script for LSTM and RNN models.
Run this script to train and save models for selected stocks.
"""

import numpy as np
import pandas as pd
import sys
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import (
    download_stock_data,
    calculate_features,
    create_sequences,
    inverse_transform_predictions,
    save_model_and_scaler,
    calculate_metrics
)


def train_models(stock_symbol, start_date, end_date):
    """
    Train LSTM and RNN models for a given stock.
    
    Args:
        stock_symbol (str): Stock symbol (e.g., 'RELIANCE.NS')
        start_date (str): Start date for training data (YYYY-MM-DD)
        end_date (str): End date for training data (YYYY-MM-DD)
    """
    print(f"\n{'='*50}")
    print(f"Processing {stock_symbol}...")
    print(f"{'='*50}")
    
    # Download data
    print(f"Downloading data for {stock_symbol}...")
    data = download_stock_data(stock_symbol, start_date, end_date)

    if data.empty:
        raise ValueError(f"No data downloaded for {stock_symbol}. Check the symbol or your network/SSL settings.")

    # Calculate features
    print("Calculating features...")
    data = calculate_features(data)

    if data.empty:
        raise ValueError(f"Feature calculation produced no rows for {stock_symbol}. Not enough historical data.")

    # Scale features
    print("Scaling features...")
    features = data[['Close', 'MA50', 'MA200', 'RSI']]
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(features)
    
    # Create sequences
    print("Creating sequences...")
    X, y = create_sequences(scaled_data, lookback=60)
    
    # Split data
    print("Splitting data (80% train, 10% val, 10% test)...")
    train_size = int(len(X) * 0.8)
    val_size = int(len(X) * 0.1)
    
    X_train = X[:train_size]
    y_train = y[:train_size]
    
    X_val = X[train_size:train_size + val_size]
    y_val = y[train_size:train_size + val_size]
    
    X_test = X[train_size + val_size:]
    y_test = y[train_size + val_size:]
    
    # Build LSTM model
    print("\nBuilding LSTM model...")
    lstm_model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mean_squared_error')
    
    # Build RNN model
    print("Building RNN model...")
    rnn_model = Sequential([
        SimpleRNN(50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
        Dropout(0.2),
        SimpleRNN(50),
        Dropout(0.2),
        Dense(1)
    ])
    rnn_model.compile(optimizer='adam', loss='mean_squared_error')
    
    # Train models
    print("\nTraining LSTM model...")
    early_stop = EarlyStopping(monitor='val_loss', patience=5)
    lstm_model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    
    print("\nTraining RNN model...")
    rnn_model.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=1
    )
    
    # Make predictions
    print("\nMaking predictions...")
    lstm_pred = lstm_model.predict(X_test, verbose=0)
    rnn_pred = rnn_model.predict(X_test, verbose=0)
    
    # Inverse transform
    lstm_pred = inverse_transform_predictions(lstm_pred.flatten(), scaler)
    rnn_pred = inverse_transform_predictions(rnn_pred.flatten(), scaler)
    actual = inverse_transform_predictions(y_test, scaler)
    
    # Calculate metrics
    print("\nCalculating metrics...")
    lstm_metrics = calculate_metrics(actual, lstm_pred)
    rnn_metrics = calculate_metrics(actual, rnn_pred)
    
    print(f"\nLSTM Model Metrics:")
    print(f"  RMSE: {lstm_metrics['RMSE']:.4f}")
    print(f"  MAE: {lstm_metrics['MAE']:.4f}")
    print(f"  Direction Accuracy: {lstm_metrics['Direction_Accuracy']:.4f}")
    
    print(f"\nRNN Model Metrics:")
    print(f"  RMSE: {rnn_metrics['RMSE']:.4f}")
    print(f"  MAE: {rnn_metrics['MAE']:.4f}")
    print(f"  Direction Accuracy: {rnn_metrics['Direction_Accuracy']:.4f}")
    
    # Save models and scalers
    print("\nSaving models...")
    save_model_and_scaler(lstm_model, scaler, stock_symbol, 'lstm')
    save_model_and_scaler(rnn_model, scaler, stock_symbol, 'rnn')
    
    return {
        'stock': stock_symbol,
        'lstm_metrics': lstm_metrics,
        'rnn_metrics': rnn_metrics
    }


def main():
    """Main function to train models for multiple stocks."""
    
    # List of Indian stocks to train
    stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS']
    
    # Training data range
    start_date = '2015-01-01'
    end_date = '2026-01-01'
    
    print("\n" + "="*70)
    print("STOCK PRICE PREDICTION - LSTM & RNN MODEL TRAINING")
    print("="*70)
    
    all_results = []
    failed_stocks = []

    for stock in stocks:
        try:
            result = train_models(stock, start_date, end_date)
            all_results.append(result)
        except Exception as e:
            print(f"\n⚠️  Skipping {stock} due to error: {e}")
            import traceback
            traceback.print_exc()
            failed_stocks.append(stock)
    
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)

    if not all_results:
        print("\n❌ No models were trained successfully.")
        if failed_stocks:
            print(f"   Failed stocks: {', '.join(failed_stocks)}")
        return

    for result in all_results:
        print(f"\n{result['stock']}:")
        print(f"  LSTM - RMSE: {result['lstm_metrics']['RMSE']:.4f}, MAE: {result['lstm_metrics']['MAE']:.4f}")
        print(f"  RNN  - RMSE: {result['rnn_metrics']['RMSE']:.4f}, MAE: {result['rnn_metrics']['MAE']:.4f}")

    if failed_stocks:
        print(f"\n⚠️  Skipped stocks (download/processing failed): {', '.join(failed_stocks)}")

    print("\n" + "="*70)
    print("✅ Training complete! Models saved to 'models' directory.")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
