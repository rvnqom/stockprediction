"""
Streamlit app for stock price prediction using pre-trained LSTM and RNN models.
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
from datetime import datetime, timedelta
from utils import (
    download_stock_data,
    calculate_features,
    create_sequences,
    prepare_data_for_prediction,
    inverse_transform_predictions,
    load_model_and_scaler,
    check_model_exists,
    calculate_metrics
)

# Page configuration
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)


def main():
    st.title("📈 Stock Price Prediction with LSTM & RNN")
    st.write("Predict stock prices using pre-trained deep learning models")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Stock selection
        st.subheader("Stock Selection")
        available_stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS']
                           
        
        selected_stock = st.selectbox(
            "Select Stock Symbol",
            available_stocks,
            help="Choose a stock to make predictions"
        )
        
        # Check if model exists
        lstm_exists = check_model_exists(selected_stock, 'lstm')
        rnn_exists = check_model_exists(selected_stock, 'rnn')
        
        if not lstm_exists and not rnn_exists:
            st.error(f"❌ No trained models found for {selected_stock}")
            st.info("Please run train.py to train models first")
            return
        
        # Model selection
        st.subheader("Model Selection")
        available_models = []
        if lstm_exists:
            available_models.append("LSTM")
        if rnn_exists:
            available_models.append("RNN")
        
        if not available_models:
            st.error("No models available")
            return
        
        selected_model = st.radio(
            "Choose Model",
            available_models,
            help="Select which model to use for prediction"
        )
        
        # Date range selection
        st.subheader("Date Range")
        col1, col2 = st.columns(2)
        
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=datetime.now() - timedelta(days=730),  # 2 years to ensure enough data
                help="Start date for historical data (need at least 15 months)"
            )
        
        with col2:
            end_date = st.date_input(
                "End Date",
                value=datetime.now(),
                help="End date for historical data"
            )
        
        if start_date >= end_date:
            st.error("Start date must be before end date")
            return
        
        # Predict button
        st.subheader("Action")
        predict_button = st.button(
            "🔮 Make Prediction",
            key="predict",
            use_container_width=True
        )
    
    # Main content area
    if predict_button:
        try:
            with st.spinner("Loading data and model..."):
                # Download stock data
                data = download_stock_data(
                    selected_stock,
                    start_date.strftime('%Y-%m-%d'),
                    end_date.strftime('%Y-%m-%d')
                )
                
                # Need at least MA200 (200) + lookback (60) = 260 rows minimum
                MIN_ROWS = 260
                if len(data) < MIN_ROWS:
                    st.error(
                        f"Not enough data for prediction: downloaded {len(data)} rows, "
                        f"need at least {MIN_ROWS}. Please select a start date at least "
                        f"15 months before the end date."
                    )
                    return
                
                # Calculate features
                data = calculate_features(data)
                
                if len(data) == 0:
                    st.error(
                        "Feature engineering produced no rows. "
                        "Please select a start date at least 15 months before the end date."
                    )
                    return

                # Load model and scaler
                model, scaler = load_model_and_scaler(selected_stock, selected_model.lower())
                
                # Prepare data for prediction
                X, prices = prepare_data_for_prediction(data, scaler, lookback=60)
                prices = pd.Series(prices)
                
                if len(X) == 0:
                    st.error(
                        f"Not enough data after feature engineering ({len(data)} rows after MA/RSI). "
                        "Please select a larger date range."
                    )
                    return
                
                # Make predictions
                predictions = model.predict(X, verbose=0)
                predictions = inverse_transform_predictions(predictions.flatten(), scaler)
                
                # Calculate metrics
                metrics = calculate_metrics(prices, predictions)
                
                # Create tabs for different views
                tab1, tab2, tab3 = st.tabs(["📊 Predictions", "📈 Model Performance", "💡 Insights"])
                
                with tab1:
                    st.subheader(f"{selected_stock} - {selected_model} Model Predictions")
                    
                    # Create DataFrame
                    df_results = pd.DataFrame({
                        'Date': data.index[-len(predictions):],
                        'Actual Price': prices,
                        'Predicted Price': predictions
                    })
                    
                    # Plot using Plotly
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=df_results['Date'],
                        y=df_results['Actual Price'],
                        mode='lines',
                        name='Actual Price',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=df_results['Date'],
                        y=df_results['Predicted Price'],
                        mode='lines',
                        name='Predicted Price',
                        line=dict(color='#ff7f0e', width=2, dash='dash')
                    ))
                    
                    fig.update_layout(
                        title=f"{selected_stock} - Actual vs Predicted Prices",
                        xaxis_title="Date",
                        yaxis_title="Price (₹)",
                        hovermode='x unified',
                        template='plotly_white',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display data table
                    st.subheader("Price Data")
                    st.dataframe(
                        df_results.set_index('Date'),
                        use_container_width=True
                    )
                    
                    # Download button
                    csv = df_results.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions as CSV",
                        data=csv,
                        file_name=f"{selected_stock}_{selected_model}_predictions.csv",
                        mime="text/csv"
                    )
                
                with tab2:
                    st.subheader("Model Performance Metrics")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "RMSE (Root Mean Squared Error)",
                            f"₹{metrics['RMSE']:.2f}",
                            help="Lower is better"
                        )
                    
                    with col2:
                        st.metric(
                            "MAE (Mean Absolute Error)",
                            f"₹{metrics['MAE']:.2f}",
                            help="Average prediction error"
                        )
                    
                    with col3:
                        st.metric(
                            "Direction Accuracy",
                            f"{metrics['Direction_Accuracy']*100:.2f}%",
                            help="Accuracy of predicting price direction"
                        )
                    
                    # Prediction error distribution
                    st.subheader("Prediction Error Distribution")
                    errors = pd.Series(prices - predictions)
                    
                    fig = px.histogram(
                        x=errors,
                        nbins=30,
                        labels={'x': 'Prediction Error (Actual - Predicted)', 'y': 'Frequency'},
                        title=f"Distribution of Prediction Errors for {selected_stock}",
                        color_discrete_sequence=['#ef553b']
                    )
                    
                    fig.update_layout(
                        showlegend=False,
                        template='plotly_white',
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Statistics
                    st.subheader("Error Statistics")
                    error_stats = pd.DataFrame({
                        'Metric': ['Mean', 'Std Dev', 'Min', 'Max', 'Q1', 'Median', 'Q3'],
                        'Value': [
                            f"₹{errors.mean():.2f}",
                            f"₹{errors.std():.2f}",
                            f"₹{errors.min():.2f}",
                            f"₹{errors.max():.2f}",
                            f"₹{errors.quantile(0.25):.2f}",
                            f"₹{errors.median():.2f}",
                            f"₹{errors.quantile(0.75):.2f}"
                        ]
                    })
                    st.dataframe(error_stats, use_container_width=True, hide_index=True)
                
                with tab3:
                    st.subheader("Trading Signals")
                    
                    # Generate trading signals based on model predictions
                    signals = []
                    for i in range(1, len(predictions)):
                        if predictions[i] > predictions[i-1]:
                            signals.append('BUY')
                        else:
                            signals.append('SELL')
                    
                    df_signals = pd.DataFrame({
                        'Date': df_results['Date'].iloc[1:].reset_index(drop=True),
                        'Predicted Price': predictions[1:],
                        'Signal': signals
                    })
                    
                    # Calculate profit
                    profit = 0
                    for i in range(1, len(predictions)):
                        if signals[i-1] == 'BUY':
                            profit += prices.iloc[i] - prices.iloc[i-1]
                    
                    st.metric(
                        "Simulated Profit (if following signals)",
                        f"₹{profit:.2f}",
                        help="Profit from trading based on model signals"
                    )
                    
                    # Trading signals chart
                    fig = go.Figure()
                    
                    fig.add_trace(go.Scatter(
                        x=df_results['Date'],
                        y=prices,
                        mode='lines',
                        name='Actual Price',
                        line=dict(color='#1f77b4', width=2)
                    ))
                    
                    # Add buy signals
                    buy_signals = df_signals[df_signals['Signal'] == 'BUY']
                    fig.add_trace(go.Scatter(
                        x=buy_signals['Date'],
                        y=buy_signals['Predicted Price'],
                        mode='markers',
                        name='Buy Signal',
                        marker=dict(size=10, color='green', symbol='triangle-up')
                    ))
                    
                    # Add sell signals
                    sell_signals = df_signals[df_signals['Signal'] == 'SELL']
                    fig.add_trace(go.Scatter(
                        x=sell_signals['Date'],
                        y=sell_signals['Predicted Price'],
                        mode='markers',
                        name='Sell Signal',
                        marker=dict(size=10, color='red', symbol='triangle-down')
                    ))
                    
                    fig.update_layout(
                        title=f"{selected_stock} - Trading Signals",
                        xaxis_title="Date",
                        yaxis_title="Price (₹)",
                        hovermode='x unified',
                        template='plotly_white',
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("Signal Log")
                    st.dataframe(df_signals, use_container_width=True, hide_index=True)
                    
                    # Model comparison option
                    st.subheader("Compare with Other Model")
                    other_model = "RNN" if selected_model == "LSTM" else "LSTM"
                    
                    if check_model_exists(selected_stock, other_model.lower()):
                        if st.button(f"Compare with {other_model} Model"):
                            with st.spinner(f"Loading {other_model} model..."):
                                other_model_obj, other_scaler = load_model_and_scaler(
                                    selected_stock, 
                                    other_model.lower()
                                )
                                
                                other_predictions = other_model_obj.predict(X, verbose=0)
                                other_predictions = inverse_transform_predictions(
                                    other_predictions.flatten(), 
                                    other_scaler
                                )
                                other_metrics = calculate_metrics(prices, other_predictions)
                                
                                st.subheader(f"Model Comparison: {selected_model} vs {other_model}")
                                
                                col1, col2 = st.columns(2)
                                
                                with col1:
                                    st.write(f"**{selected_model} Model:**")
                                    st.write(f"- RMSE: ₹{metrics['RMSE']:.2f}")
                                    st.write(f"- MAE: ₹{metrics['MAE']:.2f}")
                                    st.write(f"- Direction Accuracy: {metrics['Direction_Accuracy']*100:.2f}%")
                                
                                with col2:
                                    st.write(f"**{other_model} Model:**")
                                    st.write(f"- RMSE: ₹{other_metrics['RMSE']:.2f}")
                                    st.write(f"- MAE: ₹{other_metrics['MAE']:.2f}")
                                    st.write(f"- Direction Accuracy: {other_metrics['Direction_Accuracy']*100:.2f}%")
                    else:
                        st.info(f"{other_model} model not available for {selected_stock}")
        
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
    
    else:
        # Initial welcome message
        st.info("👈 Configure settings on the left and click 'Make Prediction' to start")
        
        st.subheader("📖 How to Use")
        st.markdown("""
        1. **Select Stock**: Choose a stock symbol from the sidebar
        2. **Choose Model**: Select between LSTM or RNN model
        3. **Set Date Range**: Specify the period for historical data
        4. **Make Prediction**: Click the button to generate predictions
        5. **View Results**: Analyze predictions, metrics, and trading signals
        """)
        
        st.subheader("🚀 Getting Started")
        st.markdown("""
        **First Time Setup:**
        1. Run the training script: `python train.py`
        2. This will train and save models for all available stocks
        3. Then launch this Streamlit app: `streamlit run app.py`
        """)
        
        st.subheader("📚 Available Stocks")
        available_stocks_info = pd.DataFrame({
            'Stock Symbol': ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'ICICIBANK.NS'],
            'Company': ['Reliance', 'Tata Consultancy Services', 'Infosys', 'HDFC Bank', 'ICICI Bank']
        })
        st.dataframe(available_stocks_info, use_container_width=True, hide_index=True)


if __name__ == '__main__':
    main()
