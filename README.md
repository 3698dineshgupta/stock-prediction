# Stock Price Prediction Using Regression and LSTM

## Objective
To predict future stock prices using Linear Regression and LSTM models and compare their accuracy.

## Dataset
- Source: Kaggle Stock Market Dataset
- Folders:
  - stocks/
  - etfs/
- Metadata File: symbols_valid_meta.xlsx (used for reference only)

## Models Used
1. Linear Regression
2. Long Short-Term Memory (LSTM)

## Technology Stack
- Python
- Flask
- Scikit-learn
- TensorFlow (Keras)
- Chart.js

## Steps to Run
1. Install dependencies
   pip install -r requirements.txt

2. Train models
   python train_models.py

3. Run Flask app
   python app.py

4. Open browser
   http://127.0.0.1:5000

## Output
- Actual vs Predicted Stock Price graph
- Model accuracy comparison
- Next day stock price prediction using LSTM
