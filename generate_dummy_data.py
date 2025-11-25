import pandas as pd
import numpy as np
import os

def generate_dummy_data(ticker, days=500):
    os.makedirs('data', exist_ok=True)
    
    # Tạo dữ liệu từ 2023 đến nay
    dates = pd.date_range(end=pd.Timestamp.now(), periods=days)
    
    # Giả lập giá ngẫu nhiên có xu hướng (Random Walk)
    price = 100
    prices = []
    for _ in range(days):
        change = np.random.normal(0, 2) # Biến động trung bình 0, độ lệch chuẩn 2
        price += change
        if price < 10: price = 10 # Giá không âm
        prices.append(price)
        
    data = {
        'Date': dates,
        'Close': prices,
        'Open': [p + np.random.uniform(-1, 1) for p in prices],
        'High': [p + np.random.uniform(0, 2) for p in prices],
        'Low': [p - np.random.uniform(0, 2) for p in prices],
        'Volume': np.random.randint(10000, 500000, days)
    }
    
    df = pd.DataFrame(data)
    
    file_path = f'data/{ticker}.csv'
    df.to_csv(file_path, index=False)
    print(f"Đã tạo dữ liệu giả lập cho {ticker} tại {file_path}")

if __name__ == "__main__":
    generate_dummy_data('VNM')
    generate_dummy_data('HPG')
    generate_dummy_data('VIC')
