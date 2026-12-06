# LSTM 기반 리그 오브 레전드 승패 예측

분 단위 골드·경험치·오브젝트 "블루 − 레드" 차이 시퀀스를 LSTM 에 넣어 승패를 예측하고,
몇 분부터 승패가 사실상 결정되는지 측정한다. (계획서: `LSTM 기반 리그 오브 레전드 승패 예측 프로젝트 계획서.docx`)

**결과 보고서: [docs/report.pdf](docs/report.pdf)** — 4,883경기 기준, 10분 약 72% · 25분 약 81% 정확도.
LSTM 은 한 시점만 보는 모델보다 낫지 않았고(차이 2%p 이내), 골드 차이가 모든 시점에서 가장 중요한 변수였다.

![시점별 정확도](results/accuracy_curve.png)

## 구조

```
config.yaml            수집/학습 설정 (API 키는 넣지 않음)
src/collect.py         Riot API 수집: league-v4 → match-v5 ids → match + timeline (호출 제한, 이어받기)
src/features.py        타임라인 JSON → 분 단위 차이 특징 시퀀스 (data/processed/sequences.npz)
src/dataset.py         분할(70/15/15), 학습셋으로만 fit 하는 정규화, T분 자르기
src/models.py          MLP / LSTM / GRU
src/train.py           실험 1: T=5,10,15,20,25 × {골드 규칙, 로지스틱, MLP, LSTM, GRU} × 시드 3개
src/evaluate.py        실험 1~5 그래프·표 (정확도 곡선, 흐름의 가치, 변수 중요도, 역전 경기, 실시간 승률)
src/baseline_kaggle.py 1단계 Kaggle 10분 데이터 기준 모델 + EDA
src/synthetic.py       [테스트 전용] Riot 형식 가짜 경기 생성 — 파이프라인 점검용
app/app.py             Streamlit 데모 (경기별 실시간 승률 + 상황 시뮬레이터)
```

## 특징 (모두 블루 − 레드)

골드, 경험치, CS(미니언+정글), 누적 킬, 드래곤, 전령, 공허 유충, 타워,
퍼스트 블러드·퍼스트 타워(블루 +1 / 레드 −1 / 아직 없음 0).
분 m 의 값은 timestamp ≤ m분 인 프레임·이벤트만 쓰고, 경기 종료 시점 부분 프레임은 버린다(누수 방지).
T 실험에서는 T분 이상 진행된 경기만, 0~T분만 사용한다.

## 실행 순서 (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

1단계 — Kaggle 기준 모델: CSV 를 `data/kaggle/high_diamond_ranked_10min.csv` 에 두고

```powershell
python src/baseline_kaggle.py
```

2단계 — Riot API 수집 (키는 24시간마다 새로 발급, 코드/깃에 넣지 말 것)

```powershell
$env:RIOT_API_KEY = "RGAPI-여기에-키"
python src/collect.py
```

끊겨도 다시 실행하면 이어서 받는다. 5,000경기 ≈ 반나절.

3단계 — 특징 → 학습 → 분석 → 데모

```powershell
python src/features.py
python src/train.py
python src/evaluate.py
streamlit run app/app.py
```

### API 키 없이 파이프라인만 시험하기

```powershell
python src/synthetic.py --n 1500
python src/features.py --raw data/synthetic_raw --out data/processed/synthetic.npz
python src/train.py --data data/processed/synthetic.npz --results results_synthetic --epochs 30
python src/evaluate.py --data data/processed/synthetic.npz --results results_synthetic
streamlit run app/app.py -- --data data/processed/synthetic.npz --results results_synthetic
```

가짜 데이터의 정확도는 실제 LoL 과 무관하다.

## 주의

- 분할은 경기 단위 무작위(층화)다. 같은 플레이어 경기가 학습/테스트에 섞일 수 있다(계획서의 '더 엄격한' 분할은 미적용).
- 수집 경기의 패치 버전은 `sequences.npz` 의 `patches` 에 기록되고 features.py 실행 시 출력된다.
- 개발용 키는 개인 테스트용. 데모를 공개하려면 Riot 운영 키 승인이 필요하다.
