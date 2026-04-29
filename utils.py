"""
Utility functions for stock price prediction with LSTM and RNN models.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import pickle


def download_stock_data(stock_symbol, start_date, end_date):
    """
    Download stock data from Yahoo Finance.

    Args:
        stock_symbol (str): Stock symbol (e.g., 'RELIANCE.NS')
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format

    Returns:
        pd.DataFrame: Stock data with OHLCV columns
    """
    df = yf.download(stock_symbol, start=start_date, end=end_date, progress=False)

    # Flatten multiindex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df['Stock'] = stock_symbol
    return df


def calculate_features(data):
    """
    Calculate technical indicators (MA50, MA200, RSI).
    
    Args:
        data (pd.DataFrame): Stock data
    
    Returns:
        pd.DataFrame: Data with calculated features
    """
    data = data.copy()
    
    # Moving averages
    data['MA50'] = data['Close'].rolling(50).mean()
    data['MA200'] = data['Close'].rolling(200).mean()
    
    # RSI calculation
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    data.dropna(inplace=True)
    
    return data


def create_sequences(scaled_data, lookback=60):
    """
    Create sequences for LSTM/RNN training.
    
    Args:
        scaled_data (np.ndarray): Scaled feature data
        lookback (int): Number of previous timesteps to use as input
    
    Returns:
        tuple: X and y arrays
    """
    X, y = [], []
    
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i])
        y.append(scaled_data[i][0])
    
    return np.array(X), np.array(y)


def prepare_data_for_prediction(data, scaler, lookback=60):
    """
    Prepare data for making predictions on new data.
    
    Args:
        data (pd.DataFrame): Stock data with features
        scaler (MinMaxScaler): Fitted scaler
        lookback (int): Number of previous timesteps
    
    Returns:
        tuple: X array and original closing prices
    """
    features = data[['Close', 'MA50', 'MA200', 'RSI']].values
    scaled_data = scaler.transform(features)
    
    X = []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i])
    
    return np.array(X), data['Close'].values[lookback:]


def inverse_transform_predictions(predictions, scaler):
    """
    Inverse transform predictions from normalized scale to original scale.
    
    Args:
        predictions (np.ndarray): Model predictions (normalized)
        scaler (MinMaxScaler): Fitted scaler
    
    Returns:
        np.ndarray: Predictions in original scale
    """
    # Reconstruct full feature matrix for inverse transform
    dummy_features = np.concatenate(
        [predictions.reshape(-1, 1), np.zeros((len(predictions), 3))],
        axis=1
    )
    
    return scaler.inverse_transform(dummy_features)[:, 0]


def save_model_and_scaler(model, scaler, stock_symbol, model_type):
    """
    Save trained model and scaler to disk.
    
    Args:
        model: Trained Keras model
        scaler (MinMaxScaler): Fitted scaler
        stock_symbol (str): Stock symbol
        model_type (str): 'lstm' or 'rnn'
    """
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_model.h5')
    model.save(model_path)
    
    # Save scaler
    scaler_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"Saved {model_type.upper()} model and scaler for {stock_symbol}")


def load_model_and_scaler(stock_symbol, model_type):
    """
    Load trained model and scaler from disk.
    
    Args:
        stock_symbol (str): Stock symbol
        model_type (str): 'lstm' or 'rnn'
    
    Returns:
        tuple: (model, scaler)
    """
    from tensorflow.keras.models import load_model
    
    models_dir = 'models'
    
    model_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_model.h5')
    scaler_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_scaler.pkl')
    
    # Load without compiling to avoid Keras version compatibility issues
    # Then recompile with the correct loss function
    model = load_model(model_path, compile=False)
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler


def check_model_exists(stock_symbol, model_type):
    """
    Check if a trained model exists.
    
    Args:
        stock_symbol (str): Stock symbol
        model_type (str): 'lstm' or 'rnn'
    
    Returns:
        bool: True if model exists, False otherwise
    """
    models_dir = 'models'
    model_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_model.h5')
    scaler_path = os.path.join(models_dir, f'{stock_symbol}_{model_type}_scaler.pkl')
    
    return os.path.exists(model_path) and os.path.exists(scaler_path)


def calculate_metrics(actual, predicted):
    """
    Calculate prediction metrics.
    
    Args:
        actual (np.ndarray): Actual prices
        predicted (np.ndarray): Predicted prices
    
    Returns:
        dict: Dictionary with RMSE, MAE, and direction accuracy
    """
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    
    # Direction accuracy
    actual_direction = np.diff(actual) > 0
    predicted_direction = np.diff(predicted) > 0
    direction_acc = np.mean(actual_direction == predicted_direction)
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'Direction_Accuracy': direction_acc
    }
