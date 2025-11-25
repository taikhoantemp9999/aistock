import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        # Scaler cho các đặc trưng (Features)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def load_data(self, ticker, start_date=None, end_date=None):
        """
        Tải dữ liệu từ file CSV.
        Args:
            ticker: Mã cổ phiếu (VD: VNM)
            start_date: Ngày bắt đầu (VD: '2018-01-01')
            end_date: Ngày kết thúc
        """
        file_path = os.path.join(self.data_dir, f"{ticker}.csv")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Không tìm thấy dữ liệu cho {ticker} tại {file_path}")
            
        df = pd.read_csv(file_path)
        
        # Chuẩn hóa tên cột (vì vnstock trả về chữ thường: time, open, close...)
        df = df.rename(columns={
            'time': 'Date',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        })
        
        # Chuyển đổi cột Date sang datetime
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)
        
        # Lọc theo ngày nếu có yêu cầu
        if start_date:
            df = df[df['Date'] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df['Date'] <= pd.to_datetime(end_date)]
            
        return df

    def fit_scaler(self, df, feature_cols):
        """
        Fit scaler chỉ trên tập train để tránh data leakage.
        """
        self.scaler.fit(df[feature_cols])
        return self.scaler

    def transform_data(self, df, feature_cols, scaler=None):
        """
        Transform dữ liệu sử dụng scaler đã fit.
        """
        if scaler is None:
            scaler = self.scaler
            
        scaled_vals = scaler.transform(df[feature_cols])
        df_scaled = pd.DataFrame(scaled_vals, columns=feature_cols, index=df.index)
        
        # Giữ lại các cột không scale (Date, Target...)
        for col in df.columns:
            if col not in feature_cols:
                df_scaled[col] = df[col]
                
        return df_scaled
