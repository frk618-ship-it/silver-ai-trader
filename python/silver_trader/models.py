"""PyTorch 模型：BiGRU / LSTM / Transformer / TimesFM（結構對應 HTML 版）；LightGBM / Chronos 見 tabular.py。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

OUTPUT_UNITS = {"price": 1, "direction": 1, "dual": 2, "logreturn": 1, "vol": 1}   # multi：輸出 horizon 個單元
# 每種演算法原本的層數（depth=0 或舊模型檔沒有 depth 時用這個，舊權重才載得回來）
DEFAULT_DEPTH = {"BiGRU": 2, "LSTM": 2, "Transformer": 1, "TimesFM": 2}


def resolve_depth(algorithm: str, depth: int | None) -> int:
    return int(depth) if depth and int(depth) > 0 else DEFAULT_DEPTH.get(algorithm, 2)


def uses_horizon(pred_target: str) -> bool:
    """Targets defined over the next H days (the model is trained for one fixed H)."""
    return pred_target in ("multi", "vol")


def output_units(pred_target: str, horizon: int = 1) -> int:
    return max(1, int(horizon)) if pred_target == "multi" else OUTPUT_UNITS[pred_target]


class BiGRUNet(nn.Module):
    """多層雙向 GRU（預設兩層），層間 dropout 0.3；取兩方向最後狀態串接。"""

    def __init__(self, n_feat: int, units: int, depth: int = 2):
        super().__init__()
        self.rnn = nn.GRU(n_feat, units, num_layers=depth, batch_first=True, bidirectional=True,
                          dropout=0.3 if depth > 1 else 0.0)
        self.out_dim = units * 2

    def forward(self, x):
        _, h = self.rnn(x)                       # h: [layers*2, B, U]
        return torch.cat([h[-2], h[-1]], dim=1)  # 最後一層的 fwd / bwd


class LSTMNet(nn.Module):
    def __init__(self, n_feat: int, units: int, depth: int = 2):
        super().__init__()
        self.rnn = nn.LSTM(n_feat, units, num_layers=depth, batch_first=True, dropout=0.3 if depth > 1 else 0.0)
        self.out_dim = units

    def forward(self, x):
        _, (h, _) = self.rnn(x)
        return h[-1]


class TransformerNet(nn.Module):
    """Dense → [Conv1D 殘差 → LayerNorm → FFN 殘差 → LayerNorm] × depth → 全域平均池化。"""

    def __init__(self, n_feat: int, units: int, depth: int = 1):
        super().__init__()
        self.inp = nn.Linear(n_feat, units)
        # the first block keeps its original attribute names so older one-block weights still load
        self.conv, self.ln1, self.ff, self.ln2 = self._block(units)
        self.more = nn.ModuleList([nn.ModuleList(self._block(units)) for _ in range(max(0, depth - 1))])
        self.out_dim = units

    @staticmethod
    def _block(units: int):
        ff = min(units * 2, 128)
        return (nn.Conv1d(units, units, kernel_size=3, padding=1), nn.LayerNorm(units, eps=1e-6),
                nn.Sequential(nn.Linear(units, ff), nn.ReLU(), nn.Dropout(0.1), nn.Linear(ff, units)),
                nn.LayerNorm(units, eps=1e-6))

    @staticmethod
    def _apply(x, conv, ln1, ff, ln2):
        a = F.relu(conv(x.transpose(1, 2)).transpose(1, 2))
        x = ln1(x + a)
        return ln2(x + ff(x))

    def forward(self, x):
        x = F.relu(self.inp(x))
        x = self._apply(x, self.conv, self.ln1, self.ff, self.ln2)
        for blk in self.more:
            x = self._apply(x, *blk)
        return x.mean(dim=1)


class _CausalBlock(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d, eps=1e-6)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(0.1), nn.Linear(ff, d))
        self.ln2 = nn.LayerNorm(d, eps=1e-6)
        self.d = d

    def forward(self, x):
        P = x.shape[1]
        s = self.q(x) @ self.k(x).transpose(1, 2) / math.sqrt(self.d)
        mask = torch.triu(torch.ones(P, P, dtype=torch.bool, device=x.device), 1)
        s = s.masked_fill(mask, -1e9)                     # 因果遮罩：看不到未來的 patch
        x = self.ln1(x + torch.softmax(s, -1) @ self.v(x))
        return self.ln2(x + self.ff(x))


class TimesFMNet(nn.Module):
    """TimesFM 風格 decoder-only：patch 化 → 殘差輸入塊 → 2 層因果注意力 → 取最後 patch → 殘差輸出塊。"""

    def __init__(self, n_feat: int, units: int, lookback: int, depth: int = 2):
        super().__init__()
        d = units
        ff = min(d * 2, 128)
        self.patch = 1
        for c in range(min(8, lookback // 2), 1, -1):
            if lookback % c == 0:
                self.patch = c
                break
        self.n_patch = lookback // self.patch
        pin = self.patch * n_feat
        self.in_hidden, self.in_proj, self.in_skip = nn.Linear(pin, d), nn.Linear(d, d), nn.Linear(pin, d)
        self.blocks = nn.ModuleList([_CausalBlock(d, ff) for _ in range(depth)])
        self.out_hidden, self.out_proj, self.out_skip = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.out_dim = d

    def forward(self, x):
        B = x.shape[0]
        x = x.reshape(B, self.n_patch, -1)
        x = self.in_proj(F.relu(self.in_hidden(x))) + self.in_skip(x)
        for b in self.blocks:
            x = b(x)
        x = x[:, -1]
        return self.out_proj(F.relu(self.out_hidden(x))) + self.out_skip(x)


class SilverModel(nn.Module):
    def __init__(self, algorithm: str, lookback: int, n_feat: int, units: int, pred_target: str, horizon: int = 1,
                 depth: int | None = None):
        super().__init__()
        self.horizon = max(1, int(horizon)) if uses_horizon(pred_target) else 1
        # 多日 / 波動目標的 (各欄平均, 各欄標準差)，訓練時決定、隨模型存檔
        self.multi_stats = None
        depth = resolve_depth(algorithm, depth)
        self.config = dict(algorithm=algorithm, lookback=lookback, n_feat=n_feat, units=units, pred_target=pred_target,
                           horizon=self.horizon, depth=depth)
        if algorithm == "BiGRU":
            self.body = BiGRUNet(n_feat, units, depth)
        elif algorithm == "LSTM":
            self.body = LSTMNet(n_feat, units, depth)
        elif algorithm == "Transformer":
            self.body = TransformerNet(n_feat, units, depth)
        elif algorithm == "TimesFM":
            self.body = TimesFMNet(n_feat, units, lookback, depth)
        else:
            raise ValueError(f"未知的演算法：{algorithm}")
        self.head = nn.Linear(self.body.out_dim, output_units(pred_target, self.horizon))
        self.pred_target = pred_target
        self.vol_residual = False
        self.vol_zrange = None

    def set_vol_residual(self, flag: bool) -> None:
        """vol target: the output is log(future vol / past-H-day vol) instead of log(future vol)."""
        self.vol_residual = bool(flag) and self.pred_target == "vol"
        self.config["vol_residual"] = self.vol_residual

    def set_vol_zrange(self, lo: float, hi: float) -> None:
        """Standardized-output range seen in training; inference clips to it (no runaway extrapolation)."""
        self.vol_zrange = (float(lo), float(hi))
        self.config["vol_zrange"] = list(self.vol_zrange)

    def set_multi_stats(self, mu, sd) -> None:
        self.multi_stats = ([float(v) for v in mu], [float(v) for v in sd])
        self.config["multi_stats"] = [list(self.multi_stats[0]), list(self.multi_stats[1])]

    def forward(self, x):
        """回傳原始輸出（direction 為 logit；dual 欄 1 為 logit）。"""
        if self.vol_residual:
            # the price level (feature 0) says nothing about a change in volatility and leaves the training
            # range whenever silver makes new highs, so a change model does not see it
            x = torch.cat([torch.zeros_like(x[..., :1]), x[..., 1:]], dim=-1)
        return self.head(self.body(x))

    @torch.no_grad()
    def predict(self, X, batch: int = 512) -> "torch.Tensor":
        """推論：direction 轉成機率；其餘維持原始尺度。回傳 numpy。"""
        self.eval()
        outs = []
        X = torch.as_tensor(X, dtype=torch.float32)
        for i in range(0, len(X), batch):
            o = self(X[i:i + batch])
            if self.pred_target == "direction":
                o = torch.sigmoid(o)
            outs.append(o)
        return torch.cat(outs).numpy() if outs else torch.empty(0, output_units(self.pred_target, self.horizon)).numpy()


def build_model(algorithm: str, lookback: int, n_feat: int, units: int, pred_target: str,
                horizon: int = 1, depth: int | None = None, **extra) -> SilverModel:
    """Neural models are SilverModel; LightGBM / Chronos come from tabular (same predict interface).

    ``extra`` carries settings only the non-neural models use (price_range, chronos_model, rounds).
    """
    from . import tabular

    if algorithm in tabular.NON_NEURAL:
        return tabular.build(algorithm, lookback, n_feat, units, pred_target, horizon, **extra)
    return SilverModel(algorithm, lookback, n_feat, units, pred_target, horizon, depth)


def save_model(model: SilverModel, path, meta: dict | None = None) -> None:
    torch.save({"config": model.config, "state": model.state_dict(), "meta": meta or {}}, path)


def load_model(path) -> tuple[SilverModel, dict]:
    # weights_only=True：只允許張量與基本型別，不會執行檔案裡的程式碼
    # （模型檔可能來自使用者上傳或雲端備份，不能用會執行 pickle 程式碼的載入方式）
    ck = torch.load(path, map_location="cpu", weights_only=True)
    c = ck["config"]
    extra = {k: c[k] for k in ("price_range", "chronos_model", "rounds") if k in c}
    m = build_model(c["algorithm"], c["lookback"], c["n_feat"], c["units"], c["pred_target"], c.get("horizon", 1),
                    depth=c.get("depth"), **extra)
    m.load_state_dict(ck["state"])
    if c.get("multi_stats"):
        m.set_multi_stats(*c["multi_stats"])
    if c.get("vol_residual"):
        m.set_vol_residual(True)
    if c.get("vol_zrange"):
        m.set_vol_zrange(*c["vol_zrange"])
    m.eval()
    return m, ck.get("meta", {})
