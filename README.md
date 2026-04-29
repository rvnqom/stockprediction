# 📈 Stock Price Prediction with LSTM & RNN

A machine learning project that predicts stock prices using Long Short-Term Memory (LSTM) and Recurrent Neural Network (RNN) models with a Streamlit web interface.

## 🎯 Project Overview

This project implements deep learning models to predict stock prices using historical data and technical indicators. It includes:

- **LSTM Model**: Captures long-term dependencies in stock price data
- **RNN Model**: Simple recurrent neural network for comparison
- **Technical Indicators**: Moving averages (MA50, MA200) and Relative Strength Index (RSI)
- **Streamlit Interface**: User-friendly web application for predictions and analysis
- **Model Persistence**: Saved trained models and scalers for quick predictions

## 📂 Directory Structure

```
stock/
├── app.py                      # Main Streamlit application
├── train.py                    # Model training script
├── utils.py                    # Utility functions
├── requirements.txt            # Python dependencies
├── models/                     # Directory for saved models and scalers
│   ├── RELIANCE.NS_lstm_model.h5
│   ├── RELIANCE.NS_lstm_scaler.pkl
│   ├── RELIANCE.NS_rnn_model.h5
│   ├── RELIANCE.NS_rnn_scaler.pkl
│   └── ... (other stocks)
└── README.md                   # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Setup Steps

1. **Clone or navigate to the project directory:**
```bash
cd c:\Users\Temp\Desktop\stock
```

2. **Create a virtual environment (optional but recommended):**
```bash

venv/Scripts/activate  # On Windows
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Getting Started

### Step 1: Train Models

Before using the Streamlit app, you need to train and save the models:

```bash
python train.py (optional)
```

This will:
- Download historical stock data from Yahoo Finance (2015-2026)
- Calculate technical indicators (MA50, MA200, RSI)
- Train both LSTM and RNN models for each stock
- Save trained models and scalers to the `models/` directory
- Display performance metrics for each model

**Supported Stocks:**
- RELIANCE.NS (Reliance Industries)
- TCS.NS (Tata Consultancy Services)
- INFY.NS (Infosys)
- HDFCBANK.NS (HDFC Bank)
- ICICIBANK.NS (ICICI Bank)
- BAJFINANCE.NS (Bajaj Finance)
- HINDUNILVR.NS (Hindustan Unilever)
- WIPRO.NS (Wipro)
- ASIANPAINT.NS (Asian Paints)

### Step 2: Run Streamlit App

After training, launch the web interface:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## 📊 Using the Streamlit App

### Configuration Panel (Sidebar)

1. **Stock Selection**: Choose a stock symbol from the dropdown
2. **Model Selection**: Select between LSTM or RNN model
3. **Date Range**: Set start and end dates for historical data
4. **Make Prediction**: Click the button to generate predictions

### Prediction Tabs

#### 📊 Predictions Tab
- Displays actual vs predicted prices
- Interactive Plotly chart for visualization
- Table with detailed price data
- CSV download option

#### 📈 Model Performance Tab
- Key metrics: RMSE, MAE, Direction Accuracy
- Error distribution histogram
- Detailed error statistics

#### 💡 Insights Tab
- Trading signals (BUY/SELL)
- Simulated profit calculation
- Signal visualization on price chart
- Model comparison (LSTM vs RNN)

## 🧠 Model Architecture

### LSTM Model
```
Input → LSTM(50, return_seq=True) → Dropout(0.2) → 
LSTM(50) → Dropout(0.2) → Dense(1) → Output
```

### RNN Model
```
Input → SimpleRNN(50, return_seq=True) → Dropout(0.2) → 
SimpleRNN(50) → Dropout(0.2) → Dense(1) → Output
```

## 📈 Technical Indicators

- **MA50**: 50-day Moving Average
- **MA200**: 200-day Moving Average
- **RSI**: Relative Strength Index (14-period)

## 📝 Data Preprocessing

1. **Feature Selection**: Close, MA50, MA200, RSI
2. **Normalization**: MinMaxScaler (0-1 range)
3. **Sequence Creation**: 60-day lookback window
4. **Train/Val/Test Split**: 80% / 10% / 10%

## 📊 Metrics Explained

- **RMSE (Root Mean Squared Error)**: Penalizes larger errors more heavily
- **MAE (Mean Absolute Error)**: Average magnitude of errors
- **Direction Accuracy**: Percentage of correct price direction predictions

## 🔧 File Descriptions

### `utils.py`
Utility functions for:
- Data downloading from Yahoo Finance
- Feature calculation and engineering
- Sequence creation for models
- Model and scaler persistence
- Prediction inverse transformation

### `train.py`
Training script that:
- Downloads historical data
- Prepares features and sequences
- Trains LSTM and RNN models
- Saves models and scalers

### `app.py`
Streamlit application providing:
- Interactive configuration panel
- Real-time predictions
- Performance visualization
- Trading signals
- Model comparison

## 📌 Important Notes

- Models are saved with `.h5` format (Keras)
- Scalers are saved with `.pkl` format (pickle)
- Each stock has separate models to account for different price patterns
- The app requires pre-trained models; run `train.py` first
- Historical data is fetched from Yahoo Finance (free)

## 🎓 Model Training Tips

- **Longer Training Data**: More data generally improves model performance
- **Epochs**: Current setting is 20; adjust based on convergence
- **Early Stopping**: Stops training if validation loss doesn't improve
- **Batch Size**: Set to 32; adjust for memory constraints

## ⚠️ Disclaimers

- **Not Financial Advice**: This tool is for educational purposes only
- **Past Performance**: Historical accuracy doesn't guarantee future predictions
- **Market Risk**: Stock markets are inherently unpredictable
- **Use with Caution**: Always conduct your own research before investing

## 🐛 Troubleshooting

### Models not found
**Solution**: Run `python train.py` to train models first

### Data download error
**Solution**: Check internet connection and verify stock symbols

### Out of memory error
**Solution**: Reduce batch size or use a shorter date range

### Slow predictions
**Solution**: This is normal for the first prediction; subsequent ones are cached

## 📚 Requirements Details

```
numpy           : Numerical computing
pandas          : Data manipulation
scikit-learn    : Machine learning utilities
tensorflow      : Deep learning framework
yfinance        : Yahoo Finance data
streamlit       : Web app framework
plotly          : Interactive visualization
ta              : Technical indicators
```

## 🚀 Future Enhancements

- [ ] Add more technical indicators (MACD, Bollinger Bands)
- [ ] Implement ensemble methods
- [ ] Add real-time prediction capability
- [ ] Support for additional stock markets
- [ ] Model interpretability (SHAP values)
- [ ] Portfolio optimization

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review Streamlit documentation
3. Check TensorFlow/Keras documentation
4. Review model training logs

## 📄 License

This project is provided as-is for educational purposes.

---

**Last Updated**: April 2026
**Python Version**: 3.8+
**Framework**: TensorFlow 2.13, Streamlit 1.28
