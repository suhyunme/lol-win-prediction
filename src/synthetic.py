"""[테스트 전용] Riot match-v5 형식을 흉내 낸 가짜 경기를 만든다.

API 키 없이 features → train → evaluate 파이프라인이 끝까지 도는지 확인하는 용도다.
여기서 나온 정확도는 실제 LoL 과 무관하다. 기본 저장 위치도 data/raw 가 아닌 data/synthetic_raw.

    python src/synthetic.py --n 1500
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT  # noqa: E402


def fake_game(rng, gid):
    skill = rng.normal(0, 1)              # 블루팀 숨은 실력 차
    dur_min = int(rng.integers(16, 42))
    dur_sec = dur_min * 60 + int(rng.integers(0, 59))
    gold = np.zeros(11); xp = np.zeros(11); cs = np.zeros(11)
    momentum = 0.0
    frames, adv = [], 0.0
    for m in range(dur_min + 1):
        events = []
        if m > 0:
            momentum = 0.8 * momentum + rng.normal(0, 0.6)
            adv = 0.12 * skill + 0.08 * momentum
            for pid in range(1, 11):
                s = 1 if pid <= 5 else -1
                gold[pid] += 350 + 40 * s * adv + rng.normal(0, 60)
                xp[pid] += 420 + 50 * s * adv + rng.normal(0, 60)
                cs[pid] += 7 + s * adv + rng.normal(0, 1)
            t0 = (m - 1) * 60000
            for _ in range(rng.poisson(0.7)):
                blue_kills = rng.random() < 1 / (1 + np.exp(-3 * adv))
                victim = int(rng.integers(6, 11) if blue_kills else rng.integers(1, 6))
                events.append({"type": "CHAMPION_KILL", "timestamp": t0 + int(rng.integers(1, 59999)),
                               "victimId": victim, "killerId": 0})
            if m >= 5 and m % 5 == 0:
                team = 100 if rng.random() < 1 / (1 + np.exp(-3 * adv)) else 200
                mt = "DRAGON" if m % 10 == 5 else ("HORDE" if m < 14 else "RIFTHERALD" if m < 20 else "BARON_NASHOR")
                events.append({"type": "ELITE_MONSTER_KILL", "timestamp": t0 + 30000,
                               "monsterType": mt, "killerTeamId": team})
            if m >= 12 and rng.random() < 0.35:
                lost = 200 if rng.random() < 1 / (1 + np.exp(-3 * adv)) else 100
                events.append({"type": "BUILDING_KILL", "timestamp": t0 + 45000,
                               "buildingType": "TOWER_BUILDING", "teamId": lost})
        pf = {str(p): {"totalGold": int(gold[p]) + 500, "xp": int(xp[p]),
                       "minionsKilled": int(cs[p] * 0.8), "jungleMinionsKilled": int(cs[p] * 0.2)}
              for p in range(1, 11)}
        frames.append({"timestamp": m * 60000 + int(rng.integers(0, 40)), "participantFrames": pf,
                       "events": events})
    frames.append({"timestamp": dur_sec * 1000, "participantFrames": frames[-1]["participantFrames"], "events": []})
    blue_win = bool(rng.random() < 1 / (1 + np.exp(-(1.2 * skill + 0.6 * momentum))))
    match = {"info": {"gameDuration": dur_sec, "gameVersion": "15.24.1.1",
                      "teams": [{"teamId": 100, "win": blue_win}, {"teamId": 200, "win": not blue_win}],
                      "participants": [{"participantId": p, "championId": int(rng.integers(1, 170))}
                                       for p in range(1, 11)]}}
    return {"match": match, "timeline": {"info": {"frames": frames}}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default=str(ROOT / "data/synthetic_raw"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(a.n):
        (out / f"FAKE_{i:05d}.json").write_text(json.dumps(fake_game(rng, i)))
    print(f"가짜 경기 {a.n}개 → {out}")
