"""1단계: Kaggle 'League of Legends Diamond Ranked Games (10 min)' 기준 모델 + 간단 EDA.

CSV 를 data/kaggle/high_diamond_ranked_10min.csv 에 두고:
    python src/baseline_kaggle.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_config, set_korean_font  # noqa: E402

set_korean_font()


def main(csv, out_dir):
    df = pd.read_csv(csv)
    y = df["blueWins"].values
    # 블루 − 레드 차이 특징 (LSTM 쪽 특징과 맞춤)
    pairs = ["Kills", "Dragons", "Heralds", "TowersDestroyed", "TotalGold", "TotalExperience",
             "TotalMinionsKilled", "TotalJungleMinionsKilled", "WardsPlaced", "WardsDestroyed", "AvgLevel"]
    X = pd.DataFrame({f"{p}_diff": df[f"blue{p}"] - df[f"red{p}"] for p in pairs})
    X["FirstBlood"] = df["blueFirstBlood"] * 2 - 1
    print(f"경기 {len(df)}, 블루 승률 {y.mean():.3f}")

    corr = X.assign(blueWins=y).corr()["blueWins"].drop("blueWins").sort_values()
    print("\n[EDA] 블루 승리와의 상관계수\n", corr.round(3))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5)); corr.plot.barh(ax=ax)
    ax.set_title("10분 시점 특징과 블루 승리의 상관 (Kaggle)"); ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(out_dir / "kaggle_corr.png", dpi=150); plt.close(fig)

    rows = []
    for seed in (0, 1, 2):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        gold = Xte["TotalGold_diff"].values
        rows.append({"seed": seed, "model": "gold_rule", "acc": accuracy_score(yte, gold > 0),
                     "auc": roc_auc_score(yte, gold)})
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        rows.append({"seed": seed, "model": "logreg", "acc": accuracy_score(yte, p > .5),
                     "auc": roc_auc_score(yte, p)})
    res = pd.DataFrame(rows).groupby("model")[["acc", "auc"]].agg(["mean", "std"]).round(4)
    res.to_csv(out_dir / "kaggle_baseline.csv")
    print("\n[기준 모델] 10분 시점 (테스트 15%, 시드 3개)\n", res)
    coef = pd.Series(clf[-1].coef_[0], index=X.columns).sort_values()
    print("\n로지스틱 회귀 계수(표준화 기준)\n", coef.round(3))


if __name__ == "__main__":
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / cfg["kaggle"]["csv_path"]))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    if not Path(a.csv).exists():
        sys.exit(f"{a.csv} 가 없습니다. Kaggle 에서 'League of Legends Diamond Ranked Games (10 min)' 을 받아 넣어 주세요.")
    main(a.csv, Path(a.out))
