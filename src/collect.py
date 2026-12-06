"""Riot API 수집: 티어별 플레이어 → 최근 솔로랭크 경기 ID → 경기 결과 + 타임라인.

사용법 (PowerShell):
    $env:RIOT_API_KEY = "RGAPI-..."
    python src/collect.py

- 개발용 키 제한(초당 20회, 2분당 100회)을 지키도록 직접 대기한다. 429가 오면 Retry-After 만큼 쉰다.
- 이미 받은 경기는 data/raw/{matchId}.json 이 있으면 건너뛴다(중단 후 재실행해도 이어서 받음).
- 원본 JSON은 {"match": ..., "timeline": ...} 형태로 그대로 저장한다.
"""
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, load_config  # noqa: E402


class RateLimiter:
    """여러 개의 (호출 수, 초) 창을 동시에 지키는 슬라이딩 윈도우."""

    def __init__(self, limits=((20, 1.0), (100, 120.0))):
        self.limits = limits
        self.calls = deque()

    def wait(self):
        while True:
            now = time.monotonic()
            longest = max(w for _, w in self.limits)
            while self.calls and now - self.calls[0] > longest:
                self.calls.popleft()
            sleep_for = 0.0
            for n, window in self.limits:
                recent = [t for t in self.calls if now - t < window]
                if len(recent) >= n:
                    sleep_for = max(sleep_for, window - (now - recent[0]) + 0.05)
            if sleep_for <= 0:
                self.calls.append(now)
                return
            time.sleep(sleep_for)


class RiotClient:
    def __init__(self, api_key, platform="kr", region="asia"):
        self.s = requests.Session()
        self.s.headers["X-Riot-Token"] = api_key
        self.platform = f"https://{platform}.api.riotgames.com"
        self.region = f"https://{region}.api.riotgames.com"
        self.limiter = RateLimiter()

    def get(self, url, params=None, retries=5):
        for _ in range(retries):
            self.limiter.wait()
            r = self.s.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 10))
                print(f"  429 rate limit → {wait}초 대기")
                time.sleep(wait)
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(5)
                continue
            if r.status_code in (401, 403):
                sys.exit(f"API 키 오류({r.status_code}). 키가 만료(24시간)됐는지 확인하세요.")
            if r.status_code == 404:
                return None
            r.raise_for_status()
        return None

    # ---- league-v4 ----
    def players(self, queue, tier, division, max_players):
        puuids = []
        if division is None:  # MASTER / GRANDMASTER / CHALLENGER
            key = {"MASTER": "masterleagues", "GRANDMASTER": "grandmasterleagues",
                   "CHALLENGER": "challengerleagues"}[tier]
            data = self.get(f"{self.platform}/lol/league/v4/{key}/by-queue/{queue}") or {}
            puuids = [e["puuid"] for e in data.get("entries", []) if e.get("puuid")]
        else:
            page = 1
            while len(puuids) < max_players:
                data = self.get(f"{self.platform}/lol/league/v4/entries/{queue}/{tier}/{division}",
                                params={"page": page})
                if not data:
                    break
                puuids += [e["puuid"] for e in data if e.get("puuid")]
                page += 1
        return puuids[:max_players]

    # ---- match-v5 ----
    def match_ids(self, puuid, queue_id, count):
        return self.get(f"{self.region}/lol/match/v5/matches/by-puuid/{puuid}/ids",
                        params={"queue": queue_id, "type": "ranked", "start": 0, "count": count}) or []

    def match(self, match_id):
        return self.get(f"{self.region}/lol/match/v5/matches/{match_id}")

    def timeline(self, match_id):
        return self.get(f"{self.region}/lol/match/v5/matches/{match_id}/timeline")


def main():
    cfg = load_config()["collect"]
    key = os.environ.get("RIOT_API_KEY")
    if not key:
        sys.exit("환경 변수 RIOT_API_KEY 가 없습니다. PowerShell: $env:RIOT_API_KEY = \"RGAPI-...\"")

    raw_dir = ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = RiotClient(key, cfg["platform"], cfg["region"])

    players_file = raw_dir / "_players.json"
    if players_file.exists():
        puuids = json.loads(players_file.read_text())
    else:
        puuids = []
        per_tier = cfg["max_players"] // len(cfg["tiers"])
        for tier, div in cfg["tiers"]:
            got = client.players(cfg["queue"], tier, div, per_tier)
            print(f"{tier} {div or ''}: 플레이어 {len(got)}명")
            puuids += got
        puuids = list(dict.fromkeys(puuids))
        players_file.write_text(json.dumps(puuids))

    done = {p.stem for p in raw_dir.glob("*_*.json") if not p.name.startswith("_")}
    print(f"이미 받은 경기: {len(done)}  / 목표: {cfg['target_matches']}")
    progress_file = raw_dir / "_players_done.json"
    players_done = set(json.loads(progress_file.read_text())) if progress_file.exists() else set()

    for i, puuid in enumerate(puuids):
        if len(done) >= cfg["target_matches"]:
            break
        if puuid in players_done:
            continue
        ids = client.match_ids(puuid, cfg["queue_id"], cfg["matches_per_player"])
        for mid in ids:
            if mid in done or len(done) >= cfg["target_matches"]:
                continue
            m = client.match(mid)
            if m is None:
                continue
            # 15분 이전에 끝난 경기는 타임라인 호출 자체를 아낀다
            if m["info"].get("gameDuration", 0) < 15 * 60:
                done.add(mid)
                continue
            tl = client.timeline(mid)
            if tl is None:
                continue
            (raw_dir / f"{mid}.json").write_text(json.dumps({"match": m, "timeline": tl}))
            done.add(mid)
        players_done.add(puuid)
        progress_file.write_text(json.dumps(sorted(players_done)))
        print(f"[{i + 1}/{len(puuids)}] 누적 경기 {len(done)}")
    print("수집 종료:", len(done))


if __name__ == "__main__":
    main()
