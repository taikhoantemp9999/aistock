from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from src.predictor import StockPredictor
from src.data_downloader import download_stock_data
import os

app = Flask(__name__)
CORS(app) # Cho phép Cross-Origin Resource Sharing

# Khởi tạo Predictor
# Giả sử dữ liệu nằm ở thư mục 'data' ngang hàng với app.py
predictor = StockPredictor(data_dir='data', model_dir='models')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/train', methods=['POST'])
def train_model():
    data = request.json
    ticker = data.get('ticker')
    if not ticker:
        return jsonify({"error": "Thiếu mã cổ phiếu (ticker)"}), 400
    
    result = predictor.train_model(ticker)
    return jsonify(result)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    ticker = data.get('ticker')
    date = data.get('date') # Optional date parameter
    
    if not ticker:
        return jsonify({"error": "Thiếu mã cổ phiếu (ticker)"}), 400
    
    try:
        result = predictor.predict_next_day(ticker, target_date=date)
        return jsonify(result)
    except Exception as e:
        print(f"Server Error in /api/predict: {str(e)}")
        return jsonify({"success": False, "error": f"Lỗi Server: {str(e)}"}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    ticker = request.args.get('ticker')
    if not ticker:
        return jsonify({"error": "Thiếu mã cổ phiếu (ticker)"}), 400
        
    result = predictor.get_historical_data(ticker)
    return jsonify(result)

@app.route('/api/download_data', methods=['POST'])
def download_data():
    """API endpoint để tải dữ liệu cổ phiếu từ vnstock"""
    data = request.json
    ticker = data.get('ticker')
    if not ticker:
        return jsonify({"success": False, "error": "Thiếu mã cổ phiếu (ticker)"}), 400
    
    # Tải dữ liệu từ vnstock
    result = download_stock_data(ticker, start_date='2018-01-01', data_dir='data')
    
    if result['success']:
        return jsonify(result), 200
    else:
        return jsonify(result), 500

if __name__ == '__main__':
    # Tạo thư mục data nếu chưa có để tránh lỗi
    os.makedirs('data', exist_ok=True)
    app.run(debug=True, port=5000)
