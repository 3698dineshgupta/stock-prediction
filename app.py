import os
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from dotenv import load_dotenv
import logging
import joblib
from utils.finnhub_api import get_live_price, get_sentiment_score

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Configuration
DATASET_DIR = 'dataset/stocks'
MODELS_DIR = 'models'
SYMBOL_META_FILE = 'dataset/symbol_valid_meta.csv'
LOOKBACK = 60
FORECAST_DAYS = 30

class StockPredictor:
    """Handle stock price prediction with LSTM and Linear Regression models"""
    
    def __init__(self, symbol, lookback=60):
        self.symbol = symbol
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.lstm_model = None
        self.lr_model = None
        self.data = None
        
    def load_data(self):
        """Load historical stock data from CSV"""
        csv_path = os.path.join(DATASET_DIR, f"{self.symbol}.csv")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Data file not found for {self.symbol}")
        
        try:
            df = pd.read_csv(csv_path)
            
            # Handle different column name variations
            close_col = self._find_column(df, ['Close', 'close', 'CLOSE', 'Adj Close'])
            if close_col is None:
                raise ValueError(f"No 'Close' price column found in {self.symbol}.csv")
            
            # Rename to standard 'Close' column
            if close_col != 'Close':
                df = df.rename(columns={close_col: 'Close'})
            
            # Handle date column
            date_col = self._find_column(df, ['Date', 'date', 'DATE', 'Timestamp', 'timestamp'])
            if date_col:
                df['Date'] = pd.to_datetime(df[date_col])
                df = df.sort_values('Date')
            
            # Remove any rows with missing Close prices
            df = df.dropna(subset=['Close'])
            
            if len(df) < self.lookback:
                raise ValueError(f"Insufficient data: {len(df)} rows, need at least {self.lookback}")
            
            self.data = df
            logger.info(f"Loaded {len(df)} rows for {self.symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data for {self.symbol}: {str(e)}")
            raise
    
    def _find_column(self, df, possible_names):
        """Find column name from list of possibilities"""
        for name in possible_names:
            if name in df.columns:
                return name
        return None
    
    def load_lstm_model(self):
        """Load pre-trained LSTM model"""
        model_path = os.path.join(MODELS_DIR, f"{self.symbol}_lstm_model.h5")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"LSTM model not found for {self.symbol}")
        
        try:
            self.lstm_model = keras.models.load_model(model_path)
            logger.info(f"Loaded LSTM model for {self.symbol}")
            return self.lstm_model
        except Exception as e:
            logger.error(f"Error loading LSTM model for {self.symbol}: {str(e)}")
            raise
    
    def load_lr_model(self):
        """Load pre-trained Linear Regression model"""
        model_path = os.path.join(MODELS_DIR, f"{self.symbol}_lr_model.pkl")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Linear Regression model not found for {self.symbol}")
        
        try:
            self.lr_model = joblib.load(model_path)
            logger.info(f"Loaded Linear Regression model for {self.symbol}")
            return self.lr_model
        except Exception as e:
            logger.error(f"Error loading LR model for {self.symbol}: {str(e)}")
            raise
    
    def prepare_prediction_data(self):
        """Prepare last N days of data for prediction"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Get close prices
        prices = self.data['Close'].values.reshape(-1, 1)
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(prices)
        
        # Get last lookback days
        if len(scaled_data) < self.lookback:
            raise ValueError(f"Not enough data for prediction. Need {self.lookback} days.")
        
        last_sequence = scaled_data[-self.lookback:]
        
        return last_sequence, scaled_data
    
    def predict_lstm(self, sentiment_score=0):
        """Predict next day's price with LSTM model"""
        if self.lstm_model is None:
            raise ValueError("LSTM model not loaded. Call load_lstm_model() first.")
        
        last_sequence, _ = self.prepare_prediction_data()
        
        # Reshape for LSTM: (1, lookback, 1)
        X = last_sequence.reshape(1, self.lookback, 1)
        
        # Make prediction
        scaled_prediction = self.lstm_model.predict(X, verbose=0)
        
        # Inverse transform to get actual price
        predicted_price = self.scaler.inverse_transform(scaled_prediction)[0][0]
        
        # Apply sentiment adjustment
        sentiment_adjustment = 1 + (sentiment_score * 0.05)
        adjusted_price = predicted_price * sentiment_adjustment
        
        return float(adjusted_price), float(predicted_price)
    
    def predict_lr(self, sentiment_score=0):
        """Predict next day's price with Linear Regression model"""
        if self.lr_model is None:
            raise ValueError("LR model not loaded. Call load_lr_model() first.")
        
        last_sequence, _ = self.prepare_prediction_data()
        
        # Flatten for Linear Regression: (1, lookback)
        X = last_sequence.flatten().reshape(1, -1)
        
        # Make prediction
        scaled_prediction = self.lr_model.predict(X)
        
        # Inverse transform to get actual price
        predicted_price = self.scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0]
        
        # Apply sentiment adjustment
        sentiment_adjustment = 1 + (sentiment_score * 0.05)
        adjusted_price = predicted_price * sentiment_adjustment
        
        return float(adjusted_price), float(predicted_price)
    
    def get_historical_prices(self, last_n=100):
        """Get last N historical prices for charting"""
        if self.data is None:
            return []
        
        prices = self.data['Close'].tail(last_n).tolist()
        return prices
    
    def check_available_models(self):
        """Check which models are available for this symbol"""
        lstm_path = os.path.join(MODELS_DIR, f"{self.symbol}_lstm_model.h5")
        lr_path = os.path.join(MODELS_DIR, f"{self.symbol}_lr_model.pkl")
        
        return {
            'lstm': os.path.exists(lstm_path),
            'lr': os.path.exists(lr_path)
        }


def load_valid_symbols():
    """Load valid symbols from metadata file"""
    try:
        if os.path.exists(SYMBOL_META_FILE):
            df = pd.read_csv(SYMBOL_META_FILE)
            symbol_col = None
            for col in ['Symbol', 'symbol', 'SYMBOL', 'Ticker', 'ticker']:
                if col in df.columns:
                    symbol_col = col
                    break
            
            if symbol_col:
                symbols = df[symbol_col].dropna().unique().tolist()
                logger.info(f"Loaded {len(symbols)} symbols from metadata")
                return sorted(symbols)
        
        # Fallback: scan dataset directory
        logger.warning("Metadata file not found, scanning dataset directory")
        symbols = []
        if os.path.exists(DATASET_DIR):
            for file in os.listdir(DATASET_DIR):
                if file.endswith('.csv'):
                    symbols.append(file.replace('.csv', ''))
        return sorted(symbols)
    
    except Exception as e:
        logger.error(f"Error loading symbols: {str(e)}")
        return []


@app.route('/')
def home():
    """Render home page"""
    symbols = load_valid_symbols()
    return render_template('index.html', symbols=symbols)


@app.route('/api/symbols', methods=['GET'])
def get_symbols():
    """API endpoint to get available symbols"""
    symbols = load_valid_symbols()
    return jsonify({
        'success': True,
        'symbols': symbols,
        'count': len(symbols)
    })


@app.route('/api/models/<symbol>', methods=['GET'])
def check_models(symbol):
    """Check which models are available for a symbol"""
    try:
        predictor = StockPredictor(symbol.upper(), lookback=LOOKBACK)
        available = predictor.check_available_models()
        
        return jsonify({
            'success': True,
            'symbol': symbol.upper(),
            'models': available
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint - uses both models"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'symbol' not in data:
            return jsonify({
                'success': False,
                'error': 'Symbol is required'
            }), 400
        
        symbol = data['symbol'].upper().strip()
        model_type = data.get('model', 'both')  # 'lstm', 'lr', or 'both'
        
        # Validate symbol
        valid_symbols = load_valid_symbols()
        if symbol not in valid_symbols:
            return jsonify({
                'success': False,
                'error': f'Invalid symbol: {symbol}'
            }), 400
        
        logger.info(f"Processing prediction request for {symbol} (model: {model_type})")
        
        # Initialize predictor
        predictor = StockPredictor(symbol, lookback=LOOKBACK)
        
        # Load data
        try:
            predictor.load_data()
        except FileNotFoundError:
            return jsonify({
                'success': False,
                'error': f'Historical data not available for {symbol}'
            }), 404
        except ValueError as e:
            return jsonify({
                'success': False,
                'error': str(e)
            }), 400
        
        # Check available models
        available_models = predictor.check_available_models()
        
        # Get live price (optional, may fail)
        live_price = None
        try:
            live_price = get_live_price(symbol)
        except Exception as e:
            logger.warning(f"Could not fetch live price for {symbol}: {str(e)}")
        
        # Get sentiment score (optional, may fail)
        sentiment_score = 0
        try:
            sentiment_score = get_sentiment_score(symbol)
        except Exception as e:
            logger.warning(f"Could not fetch sentiment for {symbol}: {str(e)}")
        
        # Make predictions based on requested model type
        predictions = {}
        
        # LSTM Prediction
        if model_type in ['lstm', 'both'] and available_models['lstm']:
            try:
                predictor.load_lstm_model()
                lstm_adjusted, lstm_base = predictor.predict_lstm(sentiment_score)
                predictions['lstm'] = {
                    'adjusted': lstm_adjusted,
                    'base': lstm_base,
                    'available': True
                }
            except Exception as e:
                logger.error(f"LSTM prediction failed: {str(e)}")
                predictions['lstm'] = {'available': False, 'error': str(e)}
        elif model_type in ['lstm', 'both']:
            predictions['lstm'] = {
                'available': False,
                'error': 'Model not trained'
            }
        
        # Linear Regression Prediction
        if model_type in ['lr', 'both'] and available_models['lr']:
            try:
                predictor.load_lr_model()
                lr_adjusted, lr_base = predictor.predict_lr(sentiment_score)
                predictions['lr'] = {
                    'adjusted': lr_adjusted,
                    'base': lr_base,
                    'available': True
                }
            except Exception as e:
                logger.error(f"LR prediction failed: {str(e)}")
                predictions['lr'] = {'available': False, 'error': str(e)}
        elif model_type in ['lr', 'both']:
            predictions['lr'] = {
                'available': False,
                'error': 'Model not trained'
            }
        
        # Check if at least one model is available
        if not any(pred.get('available', False) for pred in predictions.values()):
            return jsonify({
                'success': False,
                'error': f'No trained models available for {symbol}. Please train models first.'
            }), 404
        
        # Get historical prices for charting
        historical_prices = predictor.get_historical_prices(last_n=100)
        
        # Get last known price
        last_price = float(predictor.data['Close'].iloc[-1])
        
        # Determine primary prediction (use LSTM if available, else LR)
        if predictions.get('lstm', {}).get('available'):
            primary_prediction = predictions['lstm']['adjusted']
        elif predictions.get('lr', {}).get('available'):
            primary_prediction = predictions['lr']['adjusted']
        else:
            primary_prediction = last_price
        
        # Calculate prediction change
        prediction_change = ((primary_prediction - last_price) / last_price) * 100
        
        # Prepare response
        response = {
            'success': True,
            'symbol': symbol,
            'last_historical_price': round(last_price, 2),
            'predictions': {
                'lstm': {
                    'predicted_price': round(predictions.get('lstm', {}).get('adjusted', 0), 2),
                    'base_prediction': round(predictions.get('lstm', {}).get('base', 0), 2),
                    'available': predictions.get('lstm', {}).get('available', False),
                    'change_percent': round(((predictions.get('lstm', {}).get('adjusted', last_price) - last_price) / last_price) * 100, 2) if predictions.get('lstm', {}).get('available') else 0
                },
                'lr': {
                    'predicted_price': round(predictions.get('lr', {}).get('adjusted', 0), 2),
                    'base_prediction': round(predictions.get('lr', {}).get('base', 0), 2),
                    'available': predictions.get('lr', {}).get('available', False),
                    'change_percent': round(((predictions.get('lr', {}).get('adjusted', last_price) - last_price) / last_price) * 100, 2) if predictions.get('lr', {}).get('available') else 0
                }
            },
            'primary_prediction': round(primary_prediction, 2),
            'prediction_change_percent': round(prediction_change, 2),
            'live_price': round(live_price, 2) if live_price else None,
            'sentiment_score': round(sentiment_score, 3),
            'sentiment_impact_percent': round(sentiment_score * 5, 2),
            'historical_prices': [round(p, 2) for p in historical_prices[-60:]],
            'models_available': available_models,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        logger.info(f"Prediction successful for {symbol}")
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({
        'success': False,
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def server_error(e):
    """Handle 500 errors"""
    return jsonify({
        'success': False,
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    # Ensure required directories exist
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Run app
    app.run(debug=True, host='0.0.0.0', port=5000)