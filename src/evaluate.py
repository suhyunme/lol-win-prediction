"""train.py 결과로 실험 1~5 그래프/표를 만든다.

    python src/evaluate.py
    python src/evaluate.py --data data/processed/synthetic.npz --results results_synthetic

출력 (results/)
    accuracy_curve.png / auc_curve.png   실험 1: 시점별 정확도 곡선 (평균 ± 표준편차, 시드 3개)
    flow_value.csv                       실험 2: 골드 격차가 벌어지는/좁혀지는 경기에서 LSTM vs MLP
    importance.csv, importance.png       실험 3: permutation importance (시점별)
    comeback.csv                         실험 4: 15분 골드 우세인데 진 경기 vs 이긴 경기
    realtime_<경기ID>.png                실험 5: 실시간 승률 그래프
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import Scaler, cut_T, load_sequences, split_indices  # noqa: E402
from models import build_model  # noqa: E402
from utils import ROOT, load_config, set_korean_font  # noqa: E402

set_korean_font()

LABELS = {"gold_rule": "골드 규칙", "logreg": "로지스틱 회귀", "mlp": "MLP", "lstm": "LSTM", "gru": "GRU"}
FEAT_KO = {"gold_diff": "골드", "xp_diff": "경험치", "cs_diff": "CS", "kill_diff": "킬",
           "dragon_diff": "드래곤", "herald_diff": "전령", "grub_diff": "공허 유충", "tower_diff": "타워",
           "first_blood": "퍼스트 블러드", "first_tower": "퍼스트 타워"}


def load_torch_model(path):
    ck = torch.load(path, weights_only=False)
    m = build_model(ck["name"], ck["n_features"], ck["cfg"])
    m.load_state_dict(ck["state"]); m.eval()
    return m, Scaler.from_state(ck["scaler"])


@torch.no_grad()
def prob(model, X):
    return torch.sigmoid(model(torch.tensor(X))).numpy()


def exp1_curve(results_dir):
    df = pd.read_csv(results_dir / "metrics.csv")
    for metric, fname in [("acc", "accuracy_curve.png"), ("auc", "auc_curve.png")]:
        g = df.groupby(["model", "T"])[metric].agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name in [m for m in LABELS if m in set(g.model)]:
            s = g[g.model == name]
            ax.errorbar(s["T"], s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3, label=LABELS[name])
        ax.set_xlabel("예측 시점 T (분)"); ax.set_ylabel("정확도" if metric == "acc" else "AUC")
        ax.set_title(f"시점별 {'정확도' if metric == 'acc' else 'AUC'} (테스트, 시드 평균±표준편차)")
        ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(results_dir / fname, dpi=150); plt.close(fig)
    table = df.pivot_table(index="T", columns="model", values="acc", aggfunc="mean").round(3)
    print("\n[실험 1] 시점별 평균 정확도\n", table)


def exp2_flow(data, cfg, results_dir, seed):
    """같은 T에서 최근 5분 골드 격차가 '블루 쪽으로 벌어짐' vs '좁혀짐/역전 중'인 경기를 나눠 비교."""
    _, _, te = split_indices(len(data["y"]), data["y"], seed, cfg["split"])
    rows = []
    for T in cfg["T_list"]:
        if T < 5 or not (results_dir / "models" / f"lstm_T{T}.pt").exists():
            continue
        X, y, _ = cut_T(data, te, T)
        lead = np.sign(X[:, -1, 0])
        trend = (X[:, -1, 0] - X[:, -6, 0]) * lead  # 앞선 팀 기준 격차 변화량
        groups = {"격차 벌어지는 중": trend > 0, "격차 좁혀지는 중": trend <= 0}
        for mname in ("mlp", "lstm"):
            path = results_dir / "models" / f"{mname}_T{T}.pt"
            if not path.exists():
                continue
            model, sc = load_torch_model(path)
            p = prob(model, sc.transform(X))
            for gname, mask in groups.items():
                if mask.sum() == 0:
                    continue
                rows.append({"T": T, "model": mname, "group": gname, "n": int(mask.sum()),
                             "acc": float(((p[mask] > .5) == y[mask]).mean())})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.pivot_table(index=["T", "group", ], columns="model", values="acc").join(
            df.groupby(["T", "group"])["n"].first()).round(3)
        df["lstm-mlp"] = (df.get("lstm", np.nan) - df.get("mlp", np.nan)).round(3)
        df.to_csv(results_dir / "flow_value.csv")
        print("\n[실험 2] 흐름의 가치 (LSTM vs MLP)\n", df)


def exp3_importance(data, cfg, results_dir, seed, repeats=5):
    _, _, te = split_indices(len(data["y"]), data["y"], seed, cfg["split"])
    feats = [str(f) for f in data["features"]]
    rng = np.random.default_rng(0)
    rows = []
    for T in cfg["T_list"]:
        for mname in ("lstm", "mlp"):
            path = results_dir / "models" / f"{mname}_T{T}.pt"
            if not path.exists():
                continue
            model, sc = load_torch_model(path)
            X, y, _ = cut_T(data, te, T)
            Xs = sc.transform(X)
            base = ((prob(model, Xs) > .5) == y).mean()
            for j, f in enumerate(feats):
                drops = []
                for _ in range(repeats):
                    Xp = Xs.copy()
                    Xp[:, :, j] = Xp[rng.permutation(len(Xp)), :, j]  # 경기끼리 해당 특징 시퀀스 통째로 섞기
                    drops.append(base - ((prob(model, Xp) > .5) == y).mean())
                rows.append({"T": T, "model": mname, "feature": f, "acc_drop": float(np.mean(drops))})
    df = pd.DataFrame(rows)
    if not len(df):
        return
    df.to_csv(results_dir / "importance.csv", index=False)
    piv = df[df.model == "lstm"].pivot(index="feature", columns="T", values="acc_drop")
    piv = piv.loc[piv.mean(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 5))
    piv.rename(index=FEAT_KO).plot.barh(ax=ax)
    ax.set_xlabel("섞었을 때 정확도 하락"); ax.set_ylabel(""); ax.set_title("LSTM 변수 중요도 (permutation, 시점별)")
    ax.legend(title="T(분)"); ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(results_dir / "importance.png", dpi=150); plt.close(fig)
    rank = df[df.model == "lstm"].sort_values(["T", "acc_drop"], ascending=[True, False]) \
        .groupby("T").head(3)[["T", "feature", "acc_drop"]]
    print("\n[실험 3] 시점별 상위 3개 변수 (LSTM)\n", rank.round(4).to_string(index=False))


def exp4_comeback(data, results_dir, T=15):
    keep = np.where(data["n_minutes"] >= T)[0]
    X, y = data["X"][keep], data["y"][keep]
    feats = [str(f) for f in data["features"]]
    rows = []
    # 블루 기준으로 맞추기 위해 레드가 앞선 경기는 부호를 뒤집는다 → '앞선 팀' 관점
    s = np.sign(X[:, T, 0]); ok = s != 0
    Xl = X[ok] * s[ok, None, None]; leader_won = (y[ok] == (s[ok] > 0)).astype(int)
    for label, mask in [("앞선 팀 승리", leader_won == 1), ("역전패", leader_won == 0)]:
        r = {"group": label, "n": int(mask.sum())}
        for j, f in enumerate(feats):
            r[f"{f}@{T}"] = float(Xl[mask, T, j].mean())
        r[f"gold_trend_{T-5}to{T}"] = float((Xl[mask, T, 0] - Xl[mask, T - 5, 0]).mean())
        rows.append(r)
    df = pd.DataFrame(rows).set_index("group").T.round(2)
    df.to_csv(results_dir / "comeback.csv")
    print(f"\n[실험 4] {T}분 골드 우세 팀 기준: 승리 vs 역전패 평균 (앞선 팀 − 상대)\n", df)


def exp5_realtime(data, results_dir, match_id=None):
    path = results_dir / "models" / "lstm_realtime.pt"
    if not path.exists():
        return
    model, sc = load_torch_model(path)
    if match_id:
        i = int(np.where(data["match_ids"] == match_id)[0][0])
    else:  # 기본: 15분 골드 우세 팀이 진 25분 이상 경기(역전 경기) 중 첫 번째
        long_ = data["n_minutes"] >= 25
        comeback = long_ & (np.sign(data["X"][:, 15, 0]) != np.where(data["y"] == 1, 1, -1))
        cand = np.where(comeback)[0] if comeback.any() else np.where(long_)[0]
        i = int(cand[0]) if len(cand) else 0
    fig = plot_realtime(model, sc, data, i)
    out = results_dir / f"realtime_{data['match_ids'][i]}.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"\n[실험 5] 실시간 승률 그래프: {out}")


@torch.no_grad()
def realtime_probs(model, sc, data, i):
    n = int(data["n_minutes"][i])
    x = sc.transform(data["X"][i: i + 1, : n + 1])
    return torch.sigmoid(model.forward_all(torch.tensor(x)))[0].numpy()


def plot_realtime(model, sc, data, i):
    p = realtime_probs(model, sc, data, i)
    ev = json.loads(str(data["events"][i]))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(len(p)), p * 100, color="#1f6feb", lw=2, label="블루팀 승률")
    ax.axhline(50, color="gray", lw=.8, ls="--")
    colors = {100: "#1f6feb", 200: "#d1242f"}
    marks = {"DRAGON": "D", "BARON_NASHOR": "B", "RIFTHERALD": "H", "ELDER_DRAGON": "E", "TOWER": "T"}
    for t, kind, team in ev:
        ax.axvline(t, color=colors.get(team, "gray"), alpha=.25)
        ax.text(t, 101 if team == 100 else -6, marks.get(kind, "?"), color=colors.get(team, "gray"),
                ha="center", fontsize=8)
    ax.set_ylim(-10, 108); ax.set_xlabel("경기 시간 (분)"); ax.set_ylabel("블루팀 승률 (%)")
    result = "블루 승" if data["y"][i] == 1 else "레드 승"
    ax.set_title(f"{data['match_ids'][i]} 실시간 승률 ({result})  D=드래곤 B=바론 H=전령 T=타워")
    ax.grid(alpha=.3); fig.tight_layout()
    return fig


if __name__ == "__main__":
    cfg = load_config()["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=cfg["data_path"])
    ap.add_argument("--results", default=cfg["results_dir"])
    ap.add_argument("--match", default=None, help="실시간 그래프를 그릴 경기 ID")
    a = ap.parse_args()
    results_dir = ROOT / a.results
    data = load_sequences(ROOT / a.data)
    seed = cfg["seeds"][0]
    exp1_curve(results_dir)
    exp2_flow(data, cfg, results_dir, seed)
    exp3_importance(data, cfg, results_dir, seed)
    exp4_comeback(data, results_dir)
    exp5_realtime(data, results_dir, a.match)
