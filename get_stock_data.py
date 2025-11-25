import os
import sys
from unittest.mock import MagicMock

# Workaround for missing visualization dependencies
try:
    import vnstock_ezchart
except ImportError:
    sys.modules["vnstock_ezchart"] = MagicMock()
    sys.modules["vnstock_ezchart.mplot"] = MagicMock()
    sys.modules["wordcloud"] = MagicMock()

import pandas as pd
from vnstock import Vnstock
from datetime import datetime, timedelta

def get_stock_data(ticker, start_date='2018-01-01', end_date=None):
    """
    Tải dữ liệu lịch sử của cổ phiếu từ vnstock và lưu vào file CSV.
    
    Args:
        ticker (str): Mã cổ phiếu (VD: VNM, HPG)
        start_date (str): Ngày bắt đầu (YYYY-MM-DD)
        end_date (str): Ngày kết thúc (YYYY-MM-DD). Nếu None sẽ lấy ngày hiện tại.
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
        
    print(f"Đang tải dữ liệu cho {ticker} từ {start_date} đến {end_date}...")
    
    try:
        stock = Vnstock().stock(symbol=ticker, source='VCI')
        df = stock.quote.history(start=start_date, end=end_date, interval='1D')
        
        if df is None or df.empty:
            print(f"Không tìm thấy dữ liệu cho mã {ticker}. Vui lòng kiểm tra lại mã cổ phiếu.")
            return

        # Tạo thư mục data nếu chưa tồn tại
        os.makedirs('data', exist_ok=True)
        
        # Đường dẫn file lưu
        file_path = f'data/{ticker}.csv'
        
        # Lưu file CSV
        df.to_csv(file_path, index=False)
        print(f"Đã lưu dữ liệu thành công tại: {file_path}")
        print(f"Tổng số dòng: {len(df)}")
        print(df.head())
        
    except Exception as e:
        print(f"Có lỗi xảy ra: {e}")

if __name__ == "__main__":
    while True:
        ticker = input("Nhập mã cổ phiếu (hoặc 'exit' để thoát): ").upper().strip()
        if ticker == 'EXIT':
            break
        if not ticker:
            continue
            
        get_stock_data(ticker)
