from src.predictor import StockPredictor
import os
import pandas as pd

# Ensure data directory exists and has a file
os.makedirs('data', exist_ok=True)
dummy_path = 'data/TEST_FEEDBACK.csv'
if not os.path.exists(dummy_path):
    # Create dummy data for training (needs at least 60+ days)
    dates = pd.date_range(end=pd.Timestamp.now(), periods=200)
    df = pd.DataFrame({
        'Date': dates,
        'Open': [10] * 200,
        'High': [12] * 200,
        'Low': [8] * 200,
        'Close': [11] * 200,
        'Volume': [1000] * 200
    })
    df.to_csv(dummy_path, index=False)

predictor = StockPredictor(data_dir='data')
try:
    print("Training model for TEST_FEEDBACK...")
    result = predictor.train_model('TEST_FEEDBACK', epochs=1) # 1 epoch for speed
    
    if result['success']:
        print("Training Successful.")
        print("Keys in result:", result.keys())
        
        if 'data_info' in result and 'training_info' in result:
            print("SUCCESS: data_info and training_info present.")
            print("Data Info:", result['data_info'])
            print("Training Info:", result['training_info'])
        else:
            print("FAILURE: Missing data_info or training_info.")
    else:
        print(f"Training Failed: {result.get('error')}")
        
except Exception as e:
    print(f"ERROR: {e}")
