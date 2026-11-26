"""2-layer bidirectional LSTM classifier (keeps the base repo's LSTM idea)."""
import torch
from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, n_feat=144, n_classes=50, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):                  # x: (B, 30, 144)
        _, (h, _) = self.lstm(x)           # h: (layers*2, B, hidden)
        feat = torch.cat([h[-2], h[-1]], dim=1)   # last layer, forward + backward
        return self.head(self.drop(feat))  # logits (B, n_classes)
