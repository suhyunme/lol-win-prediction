"""실험 1: T = 5,10,15,20,25분마다 모든 모델 학습 → results/metrics.csv
추가로 실시간 승률 그래프용 '매 분 예측' LSTM 을 학습해 results/models/lstm_realtime.pt 로 저장.

    python src/train.py                      # config.yaml 기본값
    python src/train.py --data data/processed/synthetic.npz --results results_synthetic --epochs 30
"""
import argparse
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import MatchDataset, Scaler, cut_T, load_sequences, split_indices  # noqa: E402
from models import build_model  # noqa: E402
from utils import ROOT, load_config  # noqa: E402

torch.set_num_threads(max(1, torch.get_num_threads()))


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)


def metrics(y, p, score=None):
    """p: 승률 확률. 골드 규칙처럼 확률이 없으면 p=None, score(골드 차이)로 정확도/AUC만 계산."""
    if p is None:
        return {"acc": accuracy_score(y, score > 0), "auc": roc_auc_score(y, score),
                "logloss": np.nan, "brier": np.nan}
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {"acc": accuracy_score(y, p > 0.5), "auc": roc_auc_score(y, p),
            "logloss": log_loss(y, pc, labels=[0, 1]), "brier": brier_score_loss(y, pc)}


def fit_torch(model, Xtr, ytr, Xva, yva, cfg, seed):
    set_seed(seed)
    loader = DataLoader(MatchDataset(Xtr, ytr), batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    xv, yv = torch.tensor(Xva), torch.tensor(yva)
    best, best_state, bad = np.inf, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xv), yv).item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, X):
    return torch.sigmoid(model(torch.tensor(X))).numpy()


def run(data, cfg, results_dir):
    models_dir = results_dir / "models"; models_dir.mkdir(parents=True, exist_ok=True)
    n_feat = data["X"].shape[-1]
    rows = []
    for seed in cfg["seeds"]:
        tr, va, te = split_indices(len(data["y"]), data["y"], seed, cfg["split"])
        for T in cfg["T_list"]:
            Xtr, ytr, _ = cut_T(data, tr, T)
            Xva, yva, _ = cut_T(data, va, T)
            Xte, yte, _ = cut_T(data, te, T)
            if min(len(ytr), len(yva), len(yte)) < 20 or len(set(yte)) < 2:
                print(f"T={T}: 경기 수 부족, 건너뜀"); continue
            sc = Scaler().fit(Xtr)
            Str, Sva, Ste = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
            for name in cfg["models"]:
                t0 = time.time()
                if name == "gold_rule":
                    m = metrics(yte, None, score=Xte[:, -1, 0])  # T분 골드 차이 부호
                elif name == "logreg":
                    lr = LogisticRegression(max_iter=2000).fit(Str[:, -1], ytr)
                    m = metrics(yte, lr.predict_proba(Ste[:, -1])[:, 1])
                    if seed == cfg["seeds"][0]:
                        pickle.dump({"model": lr, "scaler": sc.state()}, open(models_dir / f"logreg_T{T}.pkl", "wb"))
                else:
                    model = fit_torch(build_model(name, n_feat, cfg), Str, ytr, Sva, yva, cfg, seed)
                    m = metrics(yte, predict(model, Ste))
                    if seed == cfg["seeds"][0]:
                        torch.save({"name": name, "state": model.state_dict(), "scaler": sc.state(),
                                    "n_features": n_feat, "cfg": cfg, "T": T}, models_dir / f"{name}_T{T}.pt")
                rows.append({"seed": seed, "T": T, "model": name, "n_train": len(ytr), "n_test": len(yte), **m})
                print(f"seed={seed} T={T:2d} {name:9s} acc={m['acc']:.3f} auc={m['auc']:.3f} "
                      f"({time.time() - t0:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "metrics.csv", index=False)
    summary = df.groupby(["T", "model"])[["acc", "auc", "logloss", "brier"]].agg(["mean", "std"]).round(4)
    summary.to_csv(results_dir / "metrics_summary.csv")
    print(summary)
    return df


def train_realtime(data, cfg, results_dir, seed=0):
    """매 분 손실을 주는 LSTM. 경기 하나를 넣으면 0분~끝까지 분별 승률을 낸다 (실험 5, 데모용)."""
    tr, va, _ = split_indices(len(data["y"]), data["y"], seed, cfg["split"])
    L = int(data["n_minutes"].max())
    X = data["X"][:, : L + 1]
    sc = Scaler().fit(X[tr])
    Xs = torch.tensor(sc.transform(X))
    mask = torch.tensor(~np.isnan(X[..., 0]))
    y = torch.tensor(data["y"], dtype=torch.float32)
    set_seed(seed)
    model = build_model("lstm", X.shape[-1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def loss_on(idx):
        logit = model.forward_all(Xs[idx])
        l = bce(logit, y[idx, None].expand_as(logit))
        return (l * mask[idx]).sum() / mask[idx].sum()

    best, best_state, bad = np.inf, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), cfg["batch_size"]):
            opt.zero_grad(); loss_on(perm[i:i + cfg["batch_size"]]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_on(va).item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    path = results_dir / "models" / "lstm_realtime.pt"
    torch.save({"name": "lstm", "state": model.state_dict(), "scaler": sc.state(),
                "n_features": X.shape[-1], "cfg": cfg}, path)
    print(f"실시간 승률 모델 저장: {path} (val loss {best:.4f})")


if __name__ == "__main__":
    full = load_config()
    cfg = full["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=cfg["data_path"])
    ap.add_argument("--results", default=cfg["results_dir"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    if a.epochs: cfg["epochs"] = a.epochs
    if a.seeds: cfg["seeds"] = a.seeds
    results_dir = ROOT / a.results; results_dir.mkdir(parents=True, exist_ok=True)
    data = load_sequences(ROOT / a.data)
    print(f"경기 {len(data['y'])}, 특징 {list(data['features'])}")
    run(data, cfg, results_dir)
    train_realtime(data, cfg, results_dir)
