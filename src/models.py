import torch
import torch.nn as nn


class WinMLP(nn.Module):
    """T분 시점 한 장만 보는 모델 (시간 정보 없음). 입력은 시퀀스의 마지막 시점."""

    def __init__(self, n_features, hidden=64, dropout=0.2, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x):  # x: (B, T+1, F)
        return self.net(x[:, -1]).squeeze(-1)


class WinRNN(nn.Module):
    """0~T분 시퀀스를 보는 LSTM/GRU. forward 는 마지막 분의 로짓, forward_all 은 매 분의 로짓."""

    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2, cell="lstm", **_):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_features, hidden, layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.fc = nn.Linear(hidden, 1)

    def forward_all(self, x):
        out, _ = self.rnn(x)
        return self.fc(out).squeeze(-1)  # (B, T+1)

    def forward(self, x):
        return self.forward_all(x)[:, -1]


def build_model(name, n_features, cfg):
    kw = dict(hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
    if name == "mlp":
        return WinMLP(n_features, **kw)
    if name in ("lstm", "gru"):
        return WinRNN(n_features, cell=name, **kw)
    raise ValueError(name)
