import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.model import StockMLP

class StockPredictor:
    def __init__(self, model_dir='models', data_dir='data'):
        self.model_dir = model_dir
        self.data_dir = data_dir
        self.time_steps = 60
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        os.makedirs(self.model_dir, exist_ok=True)

    def _get_model_path(self, ticker):
        return os.path.join(self.model_dir, f"{ticker}_mlp.pth")

    def _get_scaler_path(self, ticker):
        return os.path.join(self.model_dir, f"{ticker}_scaler.pkl")

    def train_model(self, ticker, epochs=100, batch_size=32, patience=15):
        # 1. Tải dữ liệu
        loader = DataLoader(self.data_dir)
        try:
            df = loader.load_data(ticker)
        except FileNotFoundError:
            return {"success": False, "error": f"Không tìm thấy dữ liệu cho {ticker}"}

        # 2. Feature Engineering
        fe = FeatureEngineer()
        df = fe.add_indicators(df)
        df = fe.create_target(df)

        # 3. Split & Scale (Tránh Data Leakage)
        # Chia dữ liệu theo thời gian: 70% Train, 15% Val, 15% Test
        train_split_idx = int(len(df) * 0.7)
        
        train_df = df.iloc[:train_split_idx]
        # Fit scaler CHỈ trên tập Train
        feature_cols = [c for c in df.columns if c not in ['Date', 'Target']]
        loader.fit_scaler(train_df, feature_cols)
        
        # Lưu scaler
        joblib.dump(loader.scaler, self._get_scaler_path(ticker))
        
        # Transform toàn bộ dữ liệu
        df_scaled = loader.transform_data(df, feature_cols)

        # 4. Create Sequences
        X, y = self._create_sequences(df_scaled[feature_cols].values, df['Target'].values)
        
        if len(X) == 0:
             return {"success": False, "error": "Dữ liệu không đủ dài"}

        # Chuyển sang Tensor
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(self.device)

        # Split Sequences (tương ứng với split DF)
        # Cần tính toán lại index cắt cho sequences vì sequences ngắn hơn df
        # Tuy nhiên, để đơn giản và an toàn, ta split theo tỷ lệ trên X
        total_samples = len(X)
        train_size = int(total_samples * 0.7)
        val_size = int(total_samples * 0.15)
        
        X_train = X_tensor[:train_size]
        y_train = y_tensor[:train_size]
        
        X_val = X_tensor[train_size : train_size + val_size]
        y_val = y_tensor[train_size : train_size + val_size]
        
        X_test = X_tensor[train_size + val_size:]
        y_test = y_tensor[train_size + val_size:]
        
        # 5. DataLoader
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = TorchDataLoader(train_dataset, batch_size=batch_size, shuffle=True) # Shuffle Train
        
        # Kiểm tra class distribution
        train_pos = y_train.sum().item()
        train_neg = len(y_train) - train_pos
        print(f"\n📊 Class Distribution (Train):")
        print(f"   TĂNG (1): {int(train_pos)} ({train_pos/len(y_train)*100:.1f}%)")
        print(f"   GIẢM (0): {int(train_neg)} ({train_neg/len(y_train)*100:.1f}%)")

        # 6. Khởi tạo Model
        input_size = X_train.shape[2]
        model = StockMLP(input_size).to(self.device)
        
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        
        print(f"⚙️ Model: MLP | LR: 0.001 | Batch: {batch_size} | Patience: {patience}")

        # 7. Training Loop với Early Stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(epochs):
            # Training Phase
            model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            
            # Validation Phase
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val)
                val_loss = criterion(val_outputs, y_val).item()
                
                # Tính Val Accuracy
                val_preds = (val_outputs > 0.5).float()
                val_acc = (val_preds == y_val).float().mean().item()

            # Logging
            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

            # Early Stopping Check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = model.state_dict()
                # Lưu model tốt nhất tạm thời
                torch.save(best_model_state, self._get_model_path(ticker))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"🛑 Early stopping at epoch {epoch+1}. Best Val Loss: {best_val_loss:.4f}")
                    break
        
        # Load best model
        if best_model_state:
            model.load_state_dict(best_model_state)

        # 8. Final Evaluation on Test Set
        model.eval()
        with torch.no_grad():
            train_outputs = model(X_train)
            train_preds = (train_outputs > 0.5).float()
            train_acc = (train_preds == y_train).float().mean().item()
            
            test_outputs = model(X_test)
            test_preds = (test_outputs > 0.5).float()
            test_acc = (test_preds == y_test).float().mean().item()
            
            # Metrics
            y_test_cpu = y_test.cpu().numpy()
            test_preds_cpu = test_preds.cpu().numpy()
            
            precision = precision_score(y_test_cpu, test_preds_cpu, zero_division=0)
            recall = recall_score(y_test_cpu, test_preds_cpu, zero_division=0)
            f1 = f1_score(y_test_cpu, test_preds_cpu, zero_division=0)
            
            # Data for chart
            test_dates = df['Date'].iloc[train_split_idx + val_size + self.time_steps:].dt.strftime('%Y-%m-%d').tolist()
            # Note: Logic lấy date này chỉ là ước lượng, cần chính xác hơn nếu muốn map 1-1
            # Tuy nhiên với mục đích hiển thị chart xu hướng thì tạm ổn.
            # Chính xác: X_test bắt đầu từ index (train_size + val_size) của X
            # X[i] tương ứng với target tại df[i + time_steps]
            # Vậy X_test[0] tương ứng df[train_size + val_size + time_steps]
            
            actuals = y_test_cpu.flatten().tolist()
            predictions = test_outputs.cpu().numpy().flatten().tolist()

        print(f"\n🏆 Final Results:")
        print(f"   Train Acc: {train_acc:.4f}")
        print(f"   Test Acc:  {test_acc:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")

        return {
            "success": True, 
            "accuracy": train_acc, 
            "val_accuracy": test_acc,
            "metrics": {
                "precision": precision,
                "recall": recall,
                "f1": f1
            },
            "data_info": {
                "total_rows": len(df),
                "start_date": df['Date'].iloc[0].strftime('%Y-%m-%d'),
                "end_date": df['Date'].iloc[-1].strftime('%Y-%m-%d')
            },
            "training_info": {
                "train_size": train_size,
                "val_size": val_size,
                "test_size": len(X_test),
                "epochs": epoch + 1
            },
            "evaluation": {
                "dates": test_dates[-len(actuals):], # Ensure length match
                "actual": actuals,
                "predicted": predictions
            }
        }

    def predict_next_day(self, ticker, target_date=None):
        try:
            model_path = self._get_model_path(ticker)
            scaler_path = self._get_scaler_path(ticker)
            
            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                return {"success": False, "error": "Chưa có model. Vui lòng huấn luyện trước."}
                
            # Load scaler
            scaler = joblib.load(scaler_path)
            
            # Load data
            loader = DataLoader(self.data_dir)
            try:
                df = loader.load_data(ticker)
            except FileNotFoundError:
                return {"success": False, "error": "Không tìm thấy dữ liệu"}
                
            fe = FeatureEngineer()
            df = fe.add_indicators(df)
            
            # Xử lý ngày cụ thể (nếu có)
            actual_result = None
            if target_date:
                try:
                    target_dt = pd.to_datetime(target_date)
                    # Tìm index của ngày đó
                    mask = df['Date'] == target_dt
                    if not mask.any():
                         return {"success": False, "error": f"Không có dữ liệu ngày {target_date}"}
                    
                    # np.where trả về tuple (array indices, ), lấy phần tử đầu tiên
                    row_idx = np.where(mask)[0][0]
                    
                    # Kiểm tra đủ dữ liệu quá khứ không
                    if row_idx < self.time_steps:
                        return {"success": False, "error": "Không đủ dữ liệu lịch sử để dự báo ngày này (Cần 60 ngày trước đó)"}
                    
                    # Cắt dữ liệu đến trước ngày target để dự báo cho ngày target
                    last_sequence = df.iloc[row_idx-self.time_steps:row_idx]
                    
                    # Lấy kết quả thực tế của ngày đó (để so sánh)
                    if row_idx < len(df):
                         actual_row = df.iloc[row_idx]
                         prev_row = df.iloc[row_idx-1]
                         is_increase = actual_row['Close'] > prev_row['Close']
                         actual_result = "TĂNG" if is_increase else "GIẢM"
    
                except Exception as e:
                    return {"success": False, "error": f"Lỗi xử lý ngày: {str(e)}"}
            else:
                # Dự báo cho ngày mai (dùng 60 ngày cuối cùng có trong dữ liệu)
                if len(df) < self.time_steps:
                    return {"success": False, "error": "Không đủ dữ liệu"}
                last_sequence = df.tail(self.time_steps)
    
            feature_cols = [c for c in df.columns if c not in ['Date', 'Target']]
            # Lọc đúng cột feature
            last_sequence = last_sequence[feature_cols]
            
            # Xử lý NaN (nếu có) bằng cách fill 0 hoặc mean
            if last_sequence.isnull().values.any():
                last_sequence = last_sequence.fillna(0)
            
            # Scale & Tensor
            scaled_seq = scaler.transform(last_sequence)
            X_pred = torch.tensor(np.array([scaled_seq]), dtype=torch.float32).to(self.device)
            
            # Load Model
            input_size = X_pred.shape[2]
            model = StockMLP(input_size).to(self.device)
            model.load_state_dict(torch.load(model_path))
            model.eval()
            
            with torch.no_grad():
                prob = model(X_pred).item()
                
            trend = "TĂNG" if prob > 0.5 else "GIẢM"
            confidence = prob if prob > 0.5 else 1 - prob
            
            result = {
                "success": True,
                "ticker": ticker,
                "prediction": trend,
                "probability": prob,
                "confidence": confidence
            }
            
            if actual_result:
                result["actual"] = actual_result
                result["date"] = target_date
                
            return result

        except Exception as e:
            print(f"❌ Error in predict_next_day: {str(e)}")
            return {"success": False, "error": f"Lỗi hệ thống: {str(e)}"}

    def _create_sequences(self, data, target, time_steps=60):
        """
        Tạo sequences cho LSTM.
        - Input: 60 ngày (từ ngày i đến i+59)
        - Target: Ngày thứ 61 (ngày i+60)
        
        LƯU Ý: Trước đây sai logic dùng target[i+time_steps-1] (ngày 60) 
        → Model học dự đoán ngày QUÁ KHỨ (đã có trong input)!
        → Phải dùng target[i+time_steps] để dự đoán TƯƠNG LAI
        """
        Xs, ys = [], []
        for i in range(len(data) - time_steps):
            Xs.append(data[i:(i + time_steps)])
            # FIX: Đổi từ i+time_steps-1 → i+time_steps
            ys.append(target[i + time_steps])  # ✅ Dự đoán ngày thứ 61
        return np.array(Xs), np.array(ys)

    def get_historical_data(self, ticker):
        loader = DataLoader(self.data_dir)
        try:
            df = loader.load_data(ticker)
            
            # Tính toán chỉ báo để vẽ biểu đồ
            fe = FeatureEngineer()
            df = fe.add_indicators(df)
            
            # Lấy dữ liệu mới nhất để phân tích ý nghĩa
            last_row = df.iloc[-1]
            analysis = {}
            
            # 1. Phân tích Xu hướng (Trend) - SMA, EMA
            close = last_row['Close']
            sma20 = last_row['SMA_20']
            sma50 = last_row['SMA_50']
            ema12 = last_row['EMA_12']
            ema26 = last_row['EMA_26']
            
            trend_text = []
            if close > sma20:
                trend_text.append("Giá > SMA20: Xu hướng ngắn hạn TĂNG.")
            else:
                trend_text.append("Giá < SMA20: Xu hướng ngắn hạn GIẢM.")
                
            if close > sma50:
                trend_text.append("Giá > SMA50: Xu hướng trung hạn TĂNG.")
            else:
                trend_text.append("Giá < SMA50: Xu hướng trung hạn GIẢM.")
            
            if ema12 > ema26:
                trend_text.append("EMA12 > EMA26: Tín hiệu tích cực (Golden Cross ngắn hạn).")
            else:
                trend_text.append("EMA12 < EMA26: Tín hiệu tiêu cực (Death Cross ngắn hạn).")
                
            analysis['trend'] = "<br>".join(trend_text)

            # 2. Phân tích Bollinger Bands
            bb_upper = last_row['BB_High']
            bb_lower = last_row['BB_Low']
            
            bb_text = []
            if close > bb_upper:
                bb_text.append("Giá vượt dải trên Bollinger: Cảnh báo QUÁ MUA, có thể điều chỉnh.")
            elif close < bb_lower:
                bb_text.append("Giá thủng dải dưới Bollinger: Cảnh báo QUÁ BÁN, có thể hồi phục.")
            else:
                bb_text.append("Giá nằm trong dải Bollinger: Biến động bình thường.")
                
            # Độ rộng dải (Bandwidth) - đo lường biến động
            bandwidth = (bb_upper - bb_lower) / sma20
            if bandwidth < 0.10: # Ngưỡng tùy chọn
                bb_text.append("Dải Bollinger thắt nút cổ chai: Báo hiệu sắp có biến động mạnh.")
            
            analysis['bollinger'] = "<br>".join(bb_text)

            # 3. Phân tích RSI
            rsi = last_row['RSI']
            if rsi > 70:
                analysis['rsi'] = f"RSI = {rsi:.2f} (>70): Vùng QUÁ MUA. Rủi ro điều chỉnh cao."
            elif rsi < 30:
                analysis['rsi'] = f"RSI = {rsi:.2f} (<30): Vùng QUÁ BÁN. Cơ hội bắt đáy tiềm năng."
            else:
                analysis['rsi'] = f"RSI = {rsi:.2f}: Trung tính (30-70). Chưa có tín hiệu đảo chiều rõ rệt."

            # 4. Phân tích MACD
            macd = last_row['MACD']
            signal = last_row['MACD_Signal']
            if macd > signal:
                analysis['macd'] = "MACD > Signal: Động lượng TĂNG đang chiếm ưu thế."
            else:
                analysis['macd'] = "MACD < Signal: Động lượng GIẢM đang chiếm ưu thế."

            # 5. Phân tích Volume
            vol = last_row['Volume']
            vol_sma = last_row['Vol_SMA_20']
            if vol > vol_sma * 1.5:
                analysis['volume'] = "Khối lượng ĐỘT BIẾN (>150% TB 20 phiên): Dòng tiền vào mạnh hoặc bán tháo mạnh."
            elif vol > vol_sma:
                analysis['volume'] = "Khối lượng cao hơn trung bình: Thanh khoản tốt."
            else:
                analysis['volume'] = "Khối lượng thấp hơn trung bình: Giao dịch ảm đạm."

            # Cắt lấy 100 ngày cuối để vẽ biểu đồ cho nhẹ
            df_chart = df.tail(100)
            
            return {
                "success": True,
                "dates": df_chart['Date'].dt.strftime('%Y-%m-%d').tolist(),
                "opens": df_chart['Open'].tolist(),
                "highs": df_chart['High'].tolist(),
                "lows": df_chart['Low'].tolist(),
                "closes": df_chart['Close'].tolist(),
                "volumes": df_chart['Volume'].tolist(),
                # Chỉ báo kỹ thuật
                "rsi": df_chart['RSI'].fillna(0).tolist(),
                "macd": df_chart['MACD'].fillna(0).tolist(),
                "macd_signal": df_chart['MACD_Signal'].fillna(0).tolist(),
                "sma20": df_chart['SMA_20'].fillna(0).tolist(),
                "sma50": df_chart['SMA_50'].fillna(0).tolist(),
                "ema12": df_chart['EMA_12'].fillna(0).tolist(),
                "ema26": df_chart['EMA_26'].fillna(0).tolist(),
                "bb_upper": df_chart['BB_High'].fillna(0).tolist(),
                "bb_lower": df_chart['BB_Low'].fillna(0).tolist(),
                "vol_sma20": df_chart['Vol_SMA_20'].fillna(0).tolist(),
                # Văn bản phân tích (Dictionary)
                "analysis": analysis
            }
        except FileNotFoundError:
             return {"success": False, "error": "Không tìm thấy dữ liệu"}
