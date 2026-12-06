"""Streamlit 데모:  streamlit run app/app.py
(가짜 데이터로 시험할 때: streamlit run app/app.py -- --data data/processed/synthetic.npz --results results_synthetic)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_sequences  # noqa: E402
from evaluate import FEAT_KO, load_torch_model, plot_realtime, prob, realtime_probs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.environ.get("LOL_DATA", "data/processed/sequences.npz"))
ap.add_argument("--results", default=os.environ.get("LOL_RESULTS", "results"))
args, _ = ap.parse_known_args()

st.set_page_config(page_title="LoL 승패 예측", layout="wide")
st.title("LSTM 기반 리그 오브 레전드 승패 예측")


@st.cache_resource
def load(data_path, results):
    data = load_sequences(ROOT / data_path)
    rt = load_torch_model(ROOT / results / "models" / "lstm_realtime.pt")
    return data, rt


data, (rt_model, rt_sc) = load(args.data, args.results)
if "synthetic" in args.data:
    st.warning("가짜(테스트용) 데이터입니다. 실제 LoL 결과가 아닙니다.")

tab1, tab2 = st.tabs(["경기별 실시간 승률", "상황 시뮬레이터"])

with tab1:
    ids = list(map(str, data["match_ids"]))
    mid = st.selectbox("경기 선택", ids)
    i = ids.index(mid)
    st.pyplot(plot_realtime(rt_model, rt_sc, data, i))
    p = realtime_probs(rt_model, rt_sc, data, i)
    n = int(data["n_minutes"][i])
    cols = st.columns(4)
    for c, m in zip(cols, [5, 10, 15, 20]):
        if m <= n:
            c.metric(f"{m}분 블루 승률", f"{p[m] * 100:.1f}%", f"골드 {data['X'][i, m, 0]:+,.0f}")
    st.caption(f"실제 결과: {'블루 승' if data['y'][i] == 1 else '레드 승'} · 경기 길이 {n}분+ · 패치 {data['patches'][i]}")

with tab2:
    st.write("T분 시점의 상황을 직접 정해 MLP(한 시점 모델)가 계산한 블루팀 승률을 봅니다. 값은 모두 블루 − 레드.")
    avail = sorted(int(p.stem.split("_T")[1]) for p in (ROOT / args.results / "models").glob("mlp_T*.pt"))
    T = st.select_slider("시점 T (분)", avail, value=avail[len(avail) // 2])
    model, sc = load_torch_model(ROOT / args.results / "models" / f"mlp_T{T}.pt")
    feats = [str(f) for f in data["features"]]
    ranges = {"gold_diff": (-15000, 15000, 0, 250), "xp_diff": (-15000, 15000, 0, 250),
              "cs_diff": (-150, 150, 0, 5), "kill_diff": (-20, 20, 0, 1), "dragon_diff": (-4, 4, 0, 1),
              "herald_diff": (-2, 2, 0, 1), "grub_diff": (-6, 6, 0, 1), "tower_diff": (-8, 8, 0, 1),
              "first_blood": (-1, 1, 0, 1), "first_tower": (-1, 1, 0, 1)}
    x = np.zeros((1, T + 1, len(feats)), dtype=np.float32)
    c1, c2 = st.columns(2)
    for j, f in enumerate(feats):
        lo, hi, v, step = ranges[f]
        with (c1 if j % 2 == 0 else c2):
            x[0, -1, j] = st.slider(FEAT_KO.get(f, f), lo, hi, v, step)
    pr = float(prob(model, sc.transform(x))[0])
    st.metric("블루팀 승률", f"{pr * 100:.1f}%")
    st.progress(pr)
