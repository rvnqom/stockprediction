"""
Configuration Guide for Stock Price Prediction Project

This file explains how to customize various aspects of the project.
"""

# ============================================================================
# 1. ADDING MORE STOCKS
# ============================================================================

# Edit the 'all_available_stocks' list in your code:

AVAILABLE_STOCKS = [
    'RELIANCE.NS',    # Default
    'TCS.NS',
    'INFY.NS',
    # Add more below:
    'WIPRO.NS',       # Wipro
    'LT.NS',          # Larsen & Toubro
    'MARUTI.NS',      # Maruti Suzuki
]

# Then re-run: python train.py


# ============================================================================
# 2. CHANGING TRAINING DATE RANGE
# ============================================================================

# In train.py, modify these lines:

start_date = '2015-01-01'  # Change to earlier date for more data
end_date = '2026-01-01'    # Or recent date


# ============================================================================
# 3. MODEL ARCHITECTURE CUSTOMIZATION
# ============================================================================

# LSTM Model (in train.py):

lstm_model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.2),
    LSTM(50),  # ← Change 50 to 64, 128, etc.
    Dropout(0.2),
    Dense(1)
])

# Options:
# - LSTM(50) → LSTM(64) : More capacity, slower training
# - LSTM(50) → LSTM(32) : Less capacity, faster training
# - Dropout(0.2) → Dropout(0.3) : More regularization


# ============================================================================
# 4. TRAINING PARAMETERS
# ============================================================================

# In train.py, modify:

lstm_model.fit(
    X_train, y_train,
    epochs=20,          # ← Number of iterations (more = better but slower)
    batch_size=32,      # ← Samples per gradient update (higher = faster but less stable)
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

# Recommended settings:
# epochs=10  : Quick training, lower accuracy
# epochs=20  : Balanced (default)
# epochs=50  : Better accuracy, much slower
#
# batch_size=16  : Better accuracy, slower
# batch_size=32  : Balanced (default)
# batch_size=64  : Faster, less accurate


# ============================================================================
# 5. TECHNICAL INDICATORS
# ============================================================================

# In utils.py calculate_features() function:

def calculate_features(data):
    data = data.copy()
    
    # Current indicators:
    data['MA50'] = data['Close'].rolling(50).mean()
    data['MA200'] = data['Close'].rolling(200).mean()
    
    # Optional additions:
    data['MA20'] = data['Close'].rolling(20).mean()    # Shorter MA
    data['MACD'] = calculate_macd(data['Close'])       # MACD
    data['STOCH'] = calculate_stochastic(data)         # Stochastic
    
    # Include new features in prepare_data:
    features = data[['Close', 'MA50', 'MA200', 'RSI', 'MA20']]  # Add 'MA20'


# ============================================================================
# 6. SEQUENCE LENGTH
# ============================================================================

# In train.py and utils.py, change lookback window:

# Current: 60 days
X, y = create_sequences(scaled_data, lookback=60)

# Change to:
# lookback=30  : Less history, faster training
# lookback=60  : Balanced (default)
# lookback=90  : More history, better long-term patterns


# ============================================================================
# 7. TRAIN/VALIDATION/TEST SPLIT
# ============================================================================

# In train.py:

train_size = int(len(X) * 0.8)  # ← 80% training
val_size = int(len(X) * 0.1)    # ← 10% validation
# Remaining 10% for testing

# Alternative splits:
# train_size = int(len(X) * 0.7)  # 70/15/15
# val_size = int(len(X) * 0.15)


# ============================================================================
# 8. EARLY STOPPING PATIENCE
# ============================================================================

# In train.py:

early_stop = EarlyStopping(monitor='val_loss', patience=5)
#                                              ↑
#                         Epochs to wait for improvement

# patience=3  : Stop training sooner (faster)
# patience=5  : Balanced (default)
# patience=10 : Train longer (potentially better accuracy)


# ============================================================================
# 9. STREAMLIT APP CUSTOMIZATION
# ============================================================================

# A. Change default date range (in app.py):

start_date = st.date_input(
    "Start Date",
    value=datetime.now() - timedelta(days=365),  # ← Change 365 to other days
    help="Start date for historical data"
)

# B. Change app title:

st.set_page_config(
    page_title="My Stock Predictor",  # ← Change title
    page_icon="📈",
    layout="wide"
)

# C. Hide/show tabs:

# Current: 3 tabs - Predictions, Performance, Insights
# Edit in app.py:

tab1, tab2, tab3 = st.tabs(["📊 Predictions", "📈 Model Performance", "💡 Insights"])

# To add more tabs:
tab4 = st.tabs([..., "📋 New Tab"])


# ============================================================================
# 10. PERFORMANCE OPTIMIZATION
# ============================================================================

# To speed up training:

# ✓ Reduce epochs (20 → 10)
# ✓ Increase batch_size (32 → 64)
# ✓ Reduce lookback (60 → 30)
# ✓ Use GPU (if available)
# ✓ Reduce date range
# ✓ Use smaller model (LSTM 50 → 32)

# To improve accuracy:

# ✓ Increase epochs (20 → 50)
# ✓ Decrease batch_size (32 → 16)
# ✓ Increase lookback (60 → 90)
# ✓ Add more features
# ✓ Use larger model (LSTM 50 → 128)
# ✓ Increase training data


# ============================================================================
# 11. GPU ACCELERATION (OPTIONAL)
# ============================================================================

# To use GPU if available:

# 1. Install CUDA and cuDNN (for NVIDIA GPUs)
# 2. Install TensorFlow GPU version:
#    pip install tensorflow[and-cuda]
# 3. Verify GPU:

import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

# If GPU detected, training will automatically use it


# ============================================================================
# 12. PREDICTION ON NEW DATA
# ============================================================================

# To make predictions on recent/future data:

# In app.py or separate script:

from utils import download_stock_data, calculate_features, load_model_and_scaler

# Download recent data
data = download_stock_data('RELIANCE.NS', '2026-01-01', '2026-04-29')

# Calculate features
data = calculate_features(data)

# Load model
model, scaler = load_model_and_scaler('RELIANCE.NS', 'lstm')

# Make prediction
# (See app.py for full implementation)


# ============================================================================
# 13. MONITORING TRAINING
# ============================================================================

# Enable verbose output to monitor training:

lstm_model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1  # ← 0=silent, 1=progress bar, 2=per-epoch
)


# ============================================================================
# 14. QUICK CUSTOMIZATION CHECKLIST
# ============================================================================

# □ Add more stocks to available_stocks list
# □ Change date range in train.py
# □ Adjust LSTM/RNN layer sizes
# □ Modify epochs and batch_size
# □ Add new technical indicators
# □ Change lookback window
# □ Customize Streamlit interface
# □ Enable GPU if available
# □ Test with small dataset first


# ============================================================================
# SUPPORT & RESOURCES
# ============================================================================

# TensorFlow Documentation:
# https://www.tensorflow.org/api_docs

# Keras Sequential Model:
# https://www.tensorflow.org/api_docs/python/tf/keras/Sequential

# Streamlit Documentation:
# https://docs.streamlit.io

# scikit-learn Scaler:
# https://scikit-learn.org/stable/modules/preprocessing.html

# yfinance Documentation:
# https://finance.yahoo.com/

# For questions, refer to README.md
