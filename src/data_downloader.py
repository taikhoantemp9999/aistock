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
from datetime import datetime

def download_stock_data(ticker, start_date='2018-01-01', end_date=None, data_dir='data'):
    """
    Tải dữ liệu lịch sử của cổ phiếu từ vnstock và lưu vào file CSV.
    
    Args:
        ticker (str): Mã cổ phiếu (VD: VNM, HPG)
        start_date (str): Ngày bắt đầu (YYYY-MM-DD)
        end_date (str): Ngày kết thúc (YYYY-MM-DD). Nếu None sẽ lấy ngày hiện tại.
        data_dir (str): Thư mục lưu file CSV
    
    Returns:
        dict: Kết quả với success, message, total_rows, file_path
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    try:
        print(f"Đang tải dữ liệu cho {ticker} từ {start_date} đến {end_date}...")
        
        stock = Vnstock().stock(symbol=ticker, source='VCI')
        df = stock.quote.history(start=start_date, end=end_date, interval='1D')
        
        if df is None or df.empty:
            return {
                "success": False,
                "error": f"Không tìm thấy dữ liệu cho mã {ticker}. Vui lòng kiểm tra lại mã cổ phiếu.",
                "total_rows": 0
            }

        # Tạo thư mục data nếu chưa tồn tại
        os.makedirs(data_dir, exist_ok=True)
        
        # Đường dẫn file lưu
        file_path = os.path.join(data_dir, f'{ticker}.csv')
        
        # Lưu file CSV
        df.to_csv(file_path, index=False)
        
        print(f"✓ Đã lưu {len(df)} dòng dữ liệu tại: {file_path}")
        
        return {
            "success": True,
            "message": f"Đã tải thành công {len(df)} dòng dữ liệu",
            "total_rows": len(df),
            "file_path": file_path,
            "start_date": df['time'].iloc[0] if 'time' in df.columns else start_date,
            "end_date": df['time'].iloc[-1] if 'time' in df.columns else end_date
        }
        
    except Exception as e:
        print(f"✗ Lỗi khi tải dữ liệu: {str(e)}")
        return {
            "success": False,
            "error": f"Có lỗi xảy ra khi tải dữ liệu: {str(e)}",
            "total_rows": 0
        }
