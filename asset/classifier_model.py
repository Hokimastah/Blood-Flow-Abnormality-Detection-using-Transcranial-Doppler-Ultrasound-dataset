import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

# pilihan_model = ['cnn', 'lstm', 'cnn_lstm', 'transformer', 'attention_cnn']

# ==========================================
# MODUL-MODUL PENDUKUNG (Building Blocks)
# ==========================================

class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.key   = nn.Conv1d(in_channels, in_channels // 8, kernel_size=1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, C, width = x.size()
        query = self.query(x).view(batch_size, -1, width).permute(0, 2, 1)
        key   = self.key(x).view(batch_size, -1, width)
        value = self.value(x).view(batch_size, -1, width)
        attention = F.softmax(torch.bmm(query, key), dim=-1)
        out = torch.bmm(value, attention.permute(0, 2, 1)).view(batch_size, C, width)
        return self.gamma * out + x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        # Conv 1
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # Conv 2
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity # Skip Connection (Residual)
        out = self.relu(out)
        return out

# ==========================================
# HELPER: SVM TRAINING
# ==========================================
def train_svm_on_model(model, train_loader, test_loader, device='cpu'):
    print(f"\n--- Training SVM (Backbone: {model.model_type.upper()}) ---")
    model.eval()
    model.to(device)
    
    # Fungsi pembantu untuk ekstrak data
    def get_feats(loader):
        feats, lbls = [], []
        with torch.no_grad():
            for inputs, labels in loader:
                f = model.forward_features(inputs.to(device))
                feats.append(f.cpu().numpy())
                lbls.append(labels.cpu().numpy())
        return np.vstack(feats), np.concatenate(lbls)

    X_train, y_train = get_feats(train_loader)
    X_test, y_test = get_feats(test_loader)
            
    clf = SVC(kernel='rbf', C=1.0)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi SVM Hybrid: {acc*100:.2f}%")
    return clf

# ==========================================
# UNIVERSAL MODEL WRAPPER
# ==========================================

class UniversalTCDModel(nn.Module):
    def __init__(self, model_type='resnet', input_length=1024, num_classes=2):
        super(UniversalTCDModel, self).__init__()
        self.model_type = model_type.lower()
        self.feature_dim = 64 # Default output dim

        print(f"--> Building Model: {self.model_type.upper()}")

        # --- A. RESNET (Deep Residual Network) ---
        if self.model_type == 'resnet':
            self.inplanes = 64
            # Stem (Layer Awal)
            self.stem = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
            )
            # Layers (ResBlocks)
            # Struktur mirip ResNet-18 tapi disesuaikan untuk 1D
            self.layer1 = self._make_resnet_layer(64, 2, stride=1)
            self.layer2 = self._make_resnet_layer(128, 2, stride=2)
            self.layer3 = self._make_resnet_layer(256, 2, stride=2)
            
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.feature_dim = 256 # Output channel terakhir dari layer3

        # --- B. CNN STANDARD ---
        elif self.model_type == 'cnn' or self.model_type == 'attention_cnn':
            self.backbone = nn.Sequential(
                nn.Conv1d(1, 16, 7, 2, 3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 5, 2, 2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(32, 64, 3, 1, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2)
            )
            if self.model_type == 'attention_cnn':
                self.attention = SelfAttention(64)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.feature_dim = 64

        # --- C. LSTM (Recurrent) ---
        elif self.model_type == 'lstm':
            self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=2, batch_first=True)
            self.feature_dim = 64

        # --- D. CNN-LSTM (Hybrid) ---
        elif self.model_type == 'cnn_lstm':
            self.cnn_extractor = nn.Sequential(
                nn.Conv1d(1, 16, 5, 2, 2), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool1d(2)
            )
            self.lstm = nn.LSTM(input_size=32, hidden_size=64, num_layers=1, batch_first=True)
            self.feature_dim = 64

        # --- E. TRANSFORMER ---
        elif self.model_type == 'transformer':
            self.d_model = 64
            self.input_proj = nn.Conv1d(1, self.d_model, kernel_size=3, padding=1)
            self.pos_encoder = PositionalEncoding(self.d_model, max_len=input_length)
            encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=4, dim_feedforward=128, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.feature_dim = self.d_model

        else:
            raise ValueError("Model type tidak dikenali.")

        # --- CLASSIFIER HEAD ---
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def _make_resnet_layer(self, planes, blocks, stride=1):
        """Helper untuk menumpuk Residual Block"""
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        layers = []
        layers.append(ResidualBlock1D(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward_features(self, x):
        # 1. RESNET FLOW
        if self.model_type == 'resnet':
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x) # Output: [Batch, 256, Reduced_Len]
            x = self.pool(x)
            x = x.view(x.size(0), -1) # [Batch, 256]

        # 2. CNN / ATTENTION CNN FLOW
        elif 'cnn' in self.model_type and 'lstm' not in self.model_type:
            x = self.backbone(x)
            if self.model_type == 'attention_cnn':
                x = self.attention(x)
            x = self.pool(x)
            x = x.view(x.size(0), -1)

        # 3. LSTM FLOW
        elif self.model_type == 'lstm':
            x = x.permute(0, 2, 1) # [Batch, Seq, Feature]
            out, (hn, cn) = self.lstm(x)
            x = hn[-1]

        # 4. CNN-LSTM FLOW
        elif self.model_type == 'cnn_lstm':
            x = self.cnn_extractor(x)
            x = x.permute(0, 2, 1)
            out, (hn, cn) = self.lstm(x)
            x = hn[-1]

        # 5. TRANSFORMER FLOW
        elif self.model_type == 'transformer':
            x = self.input_proj(x).permute(0, 2, 1)
            x = self.pos_encoder(x)
            x = self.transformer_encoder(x) # [Batch, Seq, Feature]
            x = x.permute(0, 2, 1)
            x = self.pool(x).view(x.size(0), -1)

        return x

    def forward(self, x):
        features = self.forward_features(x)
        out = self.classifier(features)
        return out

