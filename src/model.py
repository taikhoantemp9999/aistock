import torch
import torch.nn as nn

class StockMLP(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        """
        SIMPLIFIED MLP Model - BỎ LSTM vì vanishing gradient quá nặng
        Dùng pure feedforward network với BatchNorm
        """
        super(StockMLP, self).__init__()
        
        # Flatten the sequence - MLP không cần time dimension
        # Input: (batch, 60, features) → (batch, 60*features)
        self.flatten_size = 60 * input_size
        
        # MLP Architecture với BatchNorm
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout(0.2)
        
        # Output Layer
        self.out = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, seq_len=60, features)
        # Flatten to (batch, 60*features)
        batch_size = x.size(0)
        x = x.reshape(batch_size, -1)
        
        # MLP Forward
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.dropout3(x)
        
        x = self.out(x)
        x = self.sigmoid(x)
        return x
