"""시퀀스 로딩, 분할, 정규화, T분까지 자르기."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def load_sequences(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def split_indices(n, y, seed, ratios=(0.70, 0.15, 0.15)):
    """경기 단위로 한 번 나눈다(층화). 모든 T 실험에서 같은 분할을 쓰므로 T끼리 비교가 공정하다."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        a = int(len(idx) * ratios[0]); b = a + int(len(idx) * ratios[1])
        tr += list(idx[:a]); va += list(idx[a:b]); te += list(idx[b:])
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def cut_T(data, idx, T):
    """idx 중 T분 이상 진행된 경기만 골라 0~T분 시퀀스를 돌려준다. (T분 전에 끝난 경기는 제외)"""
    keep = idx[data["n_minutes"][idx] >= T]
    return data["X"][keep, : T + 1].astype(np.float32), data["y"][keep].astype(np.float32), keep


class Scaler:
    """학습 데이터로만 fit 하는 특징별 표준화."""

    def fit(self, X):  # X: (N, T+1, F)
        flat = X.reshape(-1, X.shape[-1])
        self.mean = np.nanmean(flat, 0)
        self.std = np.nanstd(flat, 0) + 1e-6
        return self

    def transform(self, X):
        return np.nan_to_num((X - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s):
        o = cls(); o.mean = np.asarray(s["mean"]); o.std = np.asarray(s["std"]); return o


class MatchDataset(Dataset):
    """seqs: (경기 수, T+1, 특징 수), labels: 블루팀 승리 여부"""

    def __init__(self, seqs, labels):
        self.x = torch.tensor(seqs, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]
