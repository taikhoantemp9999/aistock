import pandas as pd
import ta

class FeatureEngineer:
    def __init__(self):
        pass

    def add_indicators(self, df):
        """
        Thêm các chỉ báo kỹ thuật quan trọng cho dự báo xu hướng.
        """
        df = df.copy()
        
        # 1. Trend Indicators (Xu hướng)
        # SMA (Simple Moving Average)
        df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        
        # EMA (Exponential Moving Average) - Nhạy hơn với giá mới
        df['EMA_12'] = ta.trend.ema_indicator(df['Close'], window=12)
        df['EMA_26'] = ta.trend.ema_indicator(df['Close'], window=26)

        # 2. Momentum Indicators (Động lượng)
        # RSI (Relative Strength Index)
        df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
        
        # MACD (Moving Average Convergence Divergence)
        macd = ta.trend.MACD(df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_Signal'] = macd.macd_signal()

        # 3. Volatility Indicators (Biến động)
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(df['Close'], window=20, window_dev=2)
        df['BB_High'] = bb.bollinger_hband()
        df['BB_Low'] = bb.bollinger_lband()
        
        # 4. Volume Indicators (Khối lượng)
        # Volume SMA
        df['Vol_SMA_20'] = ta.trend.sma_indicator(df['Volume'], window=20)
        
        # Loại bỏ các hàng có giá trị NaN (do tính toán chỉ báo cần dữ liệu quá khứ)
        df = df.dropna()
        
        return df

    def create_target(self, df):
        """
        Tạo nhãn (Label) cho bài toán dự báo.
        Target = 1 nếu Giá Close ngày mai > Giá Close hôm nay (Tăng)
        Target = 0 nếu ngược lại (Giảm/Đi ngang)
        """
        df = df.copy()
        # Shift(-1) để lấy giá của ngày hôm sau
        df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        
        # Dòng cuối cùng sẽ không biết ngày mai ra sao -> NaN -> Xóa
        df = df.iloc[:-1]
        
        return df
