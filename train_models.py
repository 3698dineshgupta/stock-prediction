import os
import sys
import numpy as np
import pandas as pd
import argparse
import logging
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
DATASET_DIR = 'dataset/stocks'
MODELS_DIR = 'models'
LOOKBACK = 60
FORECAST_HORIZON = 1
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
EPOCHS = 100
BATCH_SIZE = 32


class ModelTrainer:
    """Train both LSTM and Linear Regression models for stock price prediction"""
    
    def __init__(self, symbol, lookback=60, forecast_horizon=1):
        self.symbol = symbol
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.lstm_model = None
        self.lr_model = None
        self.lstm_history = None
        self.data = None
        
    def load_data(self):
        """Load and preprocess stock data"""
        csv_path = os.path.join(DATASET_DIR, f"{self.symbol}.csv")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Data file not found: {csv_path}")
        
        logger.info(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Find close column
        close_col = self._find_column(df, ['Close', 'close', 'CLOSE', 'Adj Close'])
        if close_col is None:
            raise ValueError(f"No 'Close' price column found in {self.symbol}.csv")
        
        # Handle date column
        date_col = self._find_column(df, ['Date', 'date', 'DATE', 'Timestamp', 'timestamp'])
        if date_col:
            df['Date'] = pd.to_datetime(df[date_col])
            df = df.sort_values('Date')
        
        # Get close prices
        prices = df[close_col].values.reshape(-1, 1)
        
        # Remove NaN values
        prices = prices[~np.isnan(prices).any(axis=1)]
        
        if len(prices) < self.lookback + 100:
            raise ValueError(f"Insufficient data: {len(prices)} rows, need at least {self.lookback + 100}")
        
        logger.info(f"Loaded {len(prices)} price points for {self.symbol}")
        self.data = prices
        return prices
    
    def _find_column(self, df, possible_names):
        """Find column name from list of possibilities"""
        for name in possible_names:
            if name in df.columns:
                return name
        return None
    
    def create_sequences_lstm(self, data):
        """Create sequences for LSTM training"""
        X, y = [], []
        
        for i in range(len(data) - self.lookback - self.forecast_horizon + 1):
            X.append(data[i:i + self.lookback])
            y.append(data[i + self.lookback + self.forecast_horizon - 1])
        
        return np.array(X), np.array(y)
    
    def create_features_lr(self, data):
        """Create features for Linear Regression"""
        X, y = [], []
        
        for i in range(self.lookback, len(data) - self.forecast_horizon + 1):
            # Features: last N days of prices
            features = data[i - self.lookback:i].flatten()
            # Target: next day price
            target = data[i + self.forecast_horizon - 1]
            X.append(features)
            y.append(target)
        
        return np.array(X), np.array(y).flatten()
    
    def build_lstm_model(self, input_shape):
        """Build LSTM model architecture"""
        model = Sequential([
            # First LSTM layer with dropout
            LSTM(units=100, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            
            # Second LSTM layer with dropout
            LSTM(units=100, return_sequences=True),
            Dropout(0.2),
            
            # Third LSTM layer
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            
            # Dense layers
            Dense(units=25, activation='relu'),
            Dropout(0.1),
            
            # Output layer
            Dense(units=1)
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['mean_absolute_error']
        )
        
        logger.info("LSTM Model architecture:")
        model.summary(print_fn=logger.info)
        
        return model
    
    def train_lstm(self, epochs=100, batch_size=32):
        """Train the LSTM model"""
        logger.info("=" * 60)
        logger.info("TRAINING LSTM MODEL")
        logger.info("=" * 60)
        
        # Load data
        if self.data is None:
            self.load_data()
        
        prices = self.data
        
        # Scale data
        scaled_prices = self.scaler.fit_transform(prices)
        
        # Create sequences
        X, y = self.create_sequences_lstm(scaled_prices)
        
        logger.info(f"Created {len(X)} LSTM training sequences")
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=TEST_SIZE + VALIDATION_SIZE, shuffle=False
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE), shuffle=False
        )
        
        logger.info(f"LSTM Training set: {len(X_train)} samples")
        logger.info(f"LSTM Validation set: {len(X_val)} samples")
        logger.info(f"LSTM Test set: {len(X_test)} samples")
        
        # Build model
        self.lstm_model = self.build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        # Callbacks
        model_path = os.path.join(MODELS_DIR, f"{self.symbol}_lstm_model.h5")
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        logger.info("Starting LSTM training...")
        self.lstm_history = self.lstm_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate on test set
        test_loss, test_mae = self.lstm_model.evaluate(X_test, y_test, verbose=0)
        logger.info(f"LSTM Test Loss: {test_loss:.6f}")
        logger.info(f"LSTM Test MAE: {test_mae:.6f}")
        
        # Calculate metrics
        y_pred = self.lstm_model.predict(X_test, verbose=0)
        
        # Inverse transform for actual prices
        y_test_actual = self.scaler.inverse_transform(y_test)
        y_pred_actual = self.scaler.inverse_transform(y_pred)
        
        # Calculate MAPE
        mape = np.mean(np.abs((y_test_actual - y_pred_actual) / y_test_actual)) * 100
        r2 = r2_score(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        
        logger.info(f"LSTM Test MAPE: {mape:.2f}%")
        logger.info(f"LSTM Test R²: {r2:.4f}")
        logger.info(f"LSTM Test RMSE: ${rmse:.2f}")
        
        return {
            'y_test': y_test_actual,
            'y_pred': y_pred_actual,
            'mape': mape,
            'r2': r2,
            'rmse': rmse,
            'mae': test_mae
        }
    
    def train_linear_regression(self):
        """Train Linear Regression model"""
        logger.info("=" * 60)
        logger.info("TRAINING LINEAR REGRESSION MODEL")
        logger.info("=" * 60)
        
        # Load data if not already loaded
        if self.data is None:
            self.load_data()
        
        prices = self.data
        
        # Scale data
        scaled_prices = self.scaler.fit_transform(prices)
        
        # Create features
        X, y = self.create_features_lr(scaled_prices)
        
        logger.info(f"Created {len(X)} Linear Regression training samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, shuffle=False
        )
        
        logger.info(f"LR Training set: {len(X_train)} samples")
        logger.info(f"LR Test set: {len(X_test)} samples")
        
        # Train Linear Regression
        logger.info("Training Linear Regression model...")
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.lr_model.predict(X_test)
        
        # Reshape for inverse transform
        y_test_reshaped = y_test.reshape(-1, 1)
        y_pred_reshaped = y_pred.reshape(-1, 1)
        
        # Inverse transform to get actual prices
        y_test_actual = self.scaler.inverse_transform(y_test_reshaped)
        y_pred_actual = self.scaler.inverse_transform(y_pred_reshaped)
        
        # Calculate metrics
        mape = np.mean(np.abs((y_test_actual - y_pred_actual) / y_test_actual)) * 100
        r2 = r2_score(y_test_actual, y_pred_actual)
        rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))
        mae = mean_absolute_error(y_test_actual, y_pred_actual)
        
        logger.info(f"LR Test MAPE: {mape:.2f}%")
        logger.info(f"LR Test R²: {r2:.4f}")
        logger.info(f"LR Test RMSE: ${rmse:.2f}")
        logger.info(f"LR Test MAE: ${mae:.2f}")
        
        # Save model
        model_path = os.path.join(MODELS_DIR, f"{self.symbol}_lr_model.pkl")
        joblib.dump(self.lr_model, model_path)
        logger.info(f"Linear Regression model saved to {model_path}")
        
        return {
            'y_test': y_test_actual,
            'y_pred': y_pred_actual,
            'mape': mape,
            'r2': r2,
            'rmse': rmse,
            'mae': mae
        }
    
    def plot_training_comparison(self, lstm_results, lr_results):
        """Plot comparison between LSTM and Linear Regression"""
        fig = plt.figure(figsize=(16, 10))
        
        # 1. LSTM Training History (if available)
        if self.lstm_history:
            plt.subplot(2, 3, 1)
            plt.plot(self.lstm_history.history['loss'], label='Training Loss', linewidth=2)
            plt.plot(self.lstm_history.history['val_loss'], label='Validation Loss', linewidth=2)
            plt.title(f'{self.symbol} - LSTM Training Loss', fontsize=12, fontweight='bold')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 2. LSTM Predictions vs Actual
        plt.subplot(2, 3, 2)
        n_samples = min(200, len(lstm_results['y_test']))
        plt.plot(lstm_results['y_test'][-n_samples:], label='Actual Price', 
                color='blue', linewidth=2, alpha=0.7)
        plt.plot(lstm_results['y_pred'][-n_samples:], label='LSTM Predicted', 
                color='red', linewidth=2, linestyle='--', alpha=0.7)
        plt.title(f'{self.symbol} - LSTM Predictions', fontsize=12, fontweight='bold')
        plt.xlabel('Sample')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 3. Linear Regression Predictions vs Actual
        plt.subplot(2, 3, 3)
        n_samples = min(200, len(lr_results['y_test']))
        plt.plot(lr_results['y_test'][-n_samples:], label='Actual Price', 
                color='blue', linewidth=2, alpha=0.7)
        plt.plot(lr_results['y_pred'][-n_samples:], label='LR Predicted', 
                color='green', linewidth=2, linestyle='--', alpha=0.7)
        plt.title(f'{self.symbol} - Linear Regression Predictions', fontsize=12, fontweight='bold')
        plt.xlabel('Sample')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Side-by-side Comparison
        plt.subplot(2, 3, 4)
        n_samples = min(100, len(lstm_results['y_test']))
        x = np.arange(n_samples)
        plt.plot(x, lstm_results['y_test'][-n_samples:], label='Actual', 
                color='blue', linewidth=2.5, alpha=0.8)
        plt.plot(x, lstm_results['y_pred'][-n_samples:], label='LSTM', 
                color='red', linewidth=2, linestyle='--', alpha=0.7)
        plt.plot(x, lr_results['y_pred'][-n_samples:], label='Linear Reg', 
                color='green', linewidth=2, linestyle='-.', alpha=0.7)
        plt.title(f'{self.symbol} - Model Comparison', fontsize=12, fontweight='bold')
        plt.xlabel('Sample')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5. Metrics Comparison - Bar Chart
        plt.subplot(2, 3, 5)
        metrics = ['MAPE (%)', 'R² Score', 'RMSE ($)']
        lstm_values = [lstm_results['mape'], lstm_results['r2'] * 100, lstm_results['rmse']]
        lr_values = [lr_results['mape'], lr_results['r2'] * 100, lr_results['rmse']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        plt.bar(x - width/2, lstm_values, width, label='LSTM', color='red', alpha=0.7)
        plt.bar(x + width/2, lr_values, width, label='Linear Reg', color='green', alpha=0.7)
        
        plt.xlabel('Metrics')
        plt.ylabel('Value')
        plt.title(f'{self.symbol} - Performance Metrics', fontsize=12, fontweight='bold')
        plt.xticks(x, metrics)
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        # 6. Error Distribution
        plt.subplot(2, 3, 6)
        lstm_errors = np.abs(lstm_results['y_test'] - lstm_results['y_pred']).flatten()
        lr_errors = np.abs(lr_results['y_test'] - lr_results['y_pred']).flatten()
        
        plt.hist(lstm_errors, bins=50, alpha=0.6, label='LSTM Errors', color='red', edgecolor='black')
        plt.hist(lr_errors, bins=50, alpha=0.6, label='LR Errors', color='green', edgecolor='black')
        plt.xlabel('Absolute Error ($)')
        plt.ylabel('Frequency')
        plt.title(f'{self.symbol} - Error Distribution', fontsize=12, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(MODELS_DIR, f"{self.symbol}_model_comparison.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logger.info(f"Comparison plot saved to {plot_path}")
        plt.close()
    
    def train_all_models(self, epochs=100, batch_size=32):
        """Train both LSTM and Linear Regression models"""
        logger.info(f"\n{'='*60}")
        logger.info(f"TRAINING ALL MODELS FOR {self.symbol}")
        logger.info(f"{'='*60}\n")
        
        try:
            # Train LSTM
            lstm_results = self.train_lstm(epochs=epochs, batch_size=batch_size)
            
            # Train Linear Regression
            lr_results = self.train_linear_regression()
            
            # Create comparison plot
            self.plot_training_comparison(lstm_results, lr_results)
            
            # Print summary
            logger.info("\n" + "="*60)
            logger.info("TRAINING SUMMARY")
            logger.info("="*60)
            logger.info(f"\nLSTM Model:")
            logger.info(f"  MAPE: {lstm_results['mape']:.2f}%")
            logger.info(f"  R²: {lstm_results['r2']:.4f}")
            logger.info(f"  RMSE: ${lstm_results['rmse']:.2f}")
            
            logger.info(f"\nLinear Regression Model:")
            logger.info(f"  MAPE: {lr_results['mape']:.2f}%")
            logger.info(f"  R²: {lr_results['r2']:.4f}")
            logger.info(f"  RMSE: ${lr_results['rmse']:.2f}")
            
            # Determine better model
            if lstm_results['mape'] < lr_results['mape']:
                logger.info(f"\n✓ LSTM performs better (MAPE: {lstm_results['mape']:.2f}% vs {lr_results['mape']:.2f}%)")
            else:
                logger.info(f"\n✓ Linear Regression performs better (MAPE: {lr_results['mape']:.2f}% vs {lstm_results['mape']:.2f}%)")
            
            logger.info("="*60 + "\n")
            
            return True
            
        except Exception as e:
            logger.error(f"Error training models for {self.symbol}: {str(e)}")
            return False


def train_symbol(symbol, epochs=100, batch_size=32, lookback=60):
    """Train both models for a single symbol"""
    try:
        trainer = ModelTrainer(symbol, lookback=lookback)
        return trainer.train_all_models(epochs=epochs, batch_size=batch_size)
    except Exception as e:
        logger.error(f"Failed to train models for {symbol}: {str(e)}")
        return False


def train_all_symbols(epochs=100, batch_size=32):
    """Train models for all available symbols"""
    if not os.path.exists(DATASET_DIR):
        logger.error(f"Dataset directory not found: {DATASET_DIR}")
        return
    
    # Get all CSV files
    symbols = []
    for file in os.listdir(DATASET_DIR):
        if file.endswith('.csv'):
            symbols.append(file.replace('.csv', ''))
    
    if not symbols:
        logger.error("No data files found in dataset directory")
        return
    
    logger.info(f"Found {len(symbols)} symbols to train")
    
    success_count = 0
    fail_count = 0
    
    for i, symbol in enumerate(symbols, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {i}/{len(symbols)}: {symbol}")
        logger.info(f"{'='*60}")
        
        if train_symbol(symbol, epochs=epochs, batch_size=batch_size):
            success_count += 1
        else:
            fail_count += 1
    
    logger.info(f"\n{'='*60}")
    logger.info(f"TRAINING COMPLETE!")
    logger.info(f"Success: {success_count}, Failed: {fail_count}")
    logger.info(f"{'='*60}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Train LSTM and Linear Regression models for stock prediction')
    parser.add_argument('--symbol', type=str, help='Stock symbol to train (e.g., AAPL)')
    parser.add_argument('--all', action='store_true', help='Train models for all available symbols')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs for LSTM')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for LSTM training')
    parser.add_argument('--lookback', type=int, default=60, help='Lookback window size')
    
    args = parser.parse_args()
    
    # Ensure models directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    if args.all:
        train_all_symbols(epochs=args.epochs, batch_size=args.batch_size)
    elif args.symbol:
        train_symbol(args.symbol.upper(), epochs=args.epochs, batch_size=args.batch_size, lookback=args.lookback)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()