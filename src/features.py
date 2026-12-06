"""타임라인 JSON → 분 단위 "블루 − 레드" 차이 특징 시퀀스 (data/processed/sequences.npz).

저장 내용
    X          (경기 수, max_minutes+1, 특징 수)  0분~끝까지, 경기가 끝난 뒤는 NaN
    y          (경기 수,)  블루팀 승리 1 / 패배 0
    n_minutes  (경기 수,)  완전한 1분 프레임 수 (= 마지막 유효 인덱스)
    match_ids, patches, champions (경기 수, 10)  # 1~5 블루, 6~10 레드
    events     경기별 주요 이벤트 목록(JSON 문자열) — 실시간 승률 그래프용

누수 방지: 분 m 의 값은 timestamp <= m*60000 인 프레임/이벤트만 사용한다.
경기 종료 시점의 마지막 '부분 프레임'은 쓰지 않는다.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import FEATURES, ROOT, load_config  # noqa: E402

BLUE, RED = 100, 200


def team_of(pid):
    return BLUE if 1 <= pid <= 5 else RED


def sign(team):
    return 1 if team == BLUE else -1


def parse_game(match, timeline, max_minutes):
    info = match["info"]
    blue_win = next(t["win"] for t in info["teams"] if t["teamId"] == BLUE)
    frames = timeline["info"]["frames"]

    # 정확히 m분(±5초)에 찍힌 프레임만 사용 → 종료 시점 부분 프레임 제외
    full = [f for i, f in enumerate(frames) if abs(f["timestamp"] - i * 60000) < 5000]
    n_min = min(len(full) - 1, max_minutes)
    # 경기 종료 시각 이후 프레임이 남지 않게 한 번 더 자른다
    dur = info["gameDuration"]
    dur_sec = dur / 1000 if dur > 20000 else dur  # 아주 옛날 경기는 ms 단위
    n_min = min(n_min, int(dur_sec // 60))

    X = np.full((max_minutes + 1, len(FEATURES)), np.nan, dtype=np.float32)
    cum = dict(kill=0, dragon=0, herald=0, grub=0, tower=0, fb=0, ft=0)
    events_out = []

    all_events = sorted((e for f in frames for e in f.get("events", [])), key=lambda e: e["timestamp"])
    ei = 0
    for m in range(n_min + 1):
        t_end = m * 60000
        while ei < len(all_events) and all_events[ei]["timestamp"] <= t_end:
            e = all_events[ei]
            ei += 1
            typ = e.get("type")
            if typ == "CHAMPION_KILL":
                victim = e.get("victimId", 0)
                if victim:
                    killer_team = RED if team_of(victim) == BLUE else BLUE
                    cum["kill"] += sign(killer_team)
                    if cum["fb"] == 0:
                        cum["fb"] = sign(killer_team)
            elif typ == "ELITE_MONSTER_KILL":
                team = e.get("killerTeamId")
                if team not in (BLUE, RED):
                    continue
                mt = e.get("monsterType")
                key = {"DRAGON": "dragon", "RIFTHERALD": "herald", "HORDE": "grub"}.get(mt)
                if key:
                    cum[key] += sign(team)
                if mt in ("DRAGON", "BARON_NASHOR", "RIFTHERALD", "ELDER_DRAGON"):
                    events_out.append([e["timestamp"] / 60000, mt, int(team)])
            elif typ == "BUILDING_KILL" and e.get("buildingType") == "TOWER_BUILDING":
                # teamId 는 '타워를 잃은 팀'
                destroyer = RED if e.get("teamId") == BLUE else BLUE
                cum["tower"] += sign(destroyer)
                if cum["ft"] == 0:
                    cum["ft"] = sign(destroyer)
                events_out.append([e["timestamp"] / 60000, "TOWER", int(destroyer)])

        pf = full[m]["participantFrames"]
        g = xp = cs = 0
        for pid_s, p in pf.items():
            s = sign(team_of(int(pid_s)))
            g += s * p.get("totalGold", 0)
            xp += s * p.get("xp", 0)
            cs += s * (p.get("minionsKilled", 0) + p.get("jungleMinionsKilled", 0))
        X[m] = [g, xp, cs, cum["kill"], cum["dragon"], cum["herald"], cum["grub"],
                cum["tower"], cum["fb"], cum["ft"]]

    parts = sorted(info["participants"], key=lambda p: p["participantId"])
    champs = [p.get("championId", 0) for p in parts][:10]
    patch = ".".join(info.get("gameVersion", "0.0").split(".")[:2])
    return X, int(blue_win), n_min, champs, patch, events_out


def build(raw_dir, out_path, min_minutes=15, max_minutes=60):
    files = sorted(p for p in Path(raw_dir).glob("*.json") if not p.name.startswith("_"))
    Xs, ys, ns, ids, patches, champs, events = [], [], [], [], [], [], []
    skipped = 0
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        try:
            X, y, n, ch, patch, ev = parse_game(d["match"], d["timeline"], max_minutes)
        except (KeyError, StopIteration, IndexError) as err:
            print(f"  건너뜀 {p.name}: {err!r}")
            skipped += 1
            continue
        if n < min_minutes:  # 다시하기/조기 항복
            skipped += 1
            continue
        Xs.append(X); ys.append(y); ns.append(n); ids.append(p.stem)
        patches.append(patch); champs.append(ch); events.append(json.dumps(ev))
    if not Xs:
        sys.exit(f"{raw_dir} 에 사용할 수 있는 경기가 없습니다.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=np.stack(Xs), y=np.array(ys), n_minutes=np.array(ns),
                        match_ids=np.array(ids), patches=np.array(patches),
                        champions=np.array(champs), events=np.array(events), features=np.array(FEATURES))
    y = np.array(ys)
    print(f"저장: {out_path}  경기 {len(ys)} (제외 {skipped}), 블루 승률 {y.mean():.3f}, "
          f"패치 {sorted(set(patches))}")


if __name__ == "__main__":
    import argparse
    cfg = load_config()["features"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / cfg["raw_dir"]))
    ap.add_argument("--out", default=str(ROOT / cfg["out_path"]))
    a = ap.parse_args()
    build(a.raw, a.out, cfg["min_minutes"], cfg["max_minutes"])
