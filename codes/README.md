# 상대는 이번 턴에 교체할까? (포켓몬 챔피언스 싱글 교체 예측)

포켓몬 챔피언스 싱글(Battle Stadium Singles) 리플레이로 상대가 이번 턴에 교체할지 예측하는 이진 분류 모델을 만들었습니다. 명지대 2026-2학기 머신러닝 수업의 기말 프로젝트입니다.

- **정답(1)**: 바로 교체했거나, 공격 후 교체하는 기술(U-turn, Volt Switch, Flip Turn, Parting Shot, Teleport, Chilly Reception, Shed Tail)을 쓴 경우
- **입력**: 그 턴에 상대도 볼 수 있는 정보로 만든 변수 13개. 상성 불리·유리, 능력치 랭크 5개, 교체 가능한 포켓몬 수, HP, 공개된 벤치의 상성, 지금까지 교체한 횟수, 나온 지 몇 턴째인지
- **데이터**: 5,190경기 90,283행. 경기 단위로 학습/검증/테스트 = 3,131 / 1,046 / 1,013경기

## 결과 (테스트)

| 모델                            | 테스트 AUC |
| ------------------------------- | ---------- |
| 선형회귀                        | 0.688      |
| 로지스틱 회귀                   | 0.693      |
| 의사결정나무 (깊이 10)          | 0.684      |
| KNN (K=401)                     | 0.696      |
| 랜덤포레스트 (200그루, 깊이 12) | 0.699      |

모델끼리 AUC 차이가 작아서, 이유를 설명하기 쉬운 로지스틱 회귀를 최종 모델로 골랐습니다. 임계값은 정확도가 아니라 오류 비용으로 정했습니다. 교체를 놓친 손해를 헛된 대비의 3배로 보면 임계값은 0.277입니다. 이때 재현율은 27.6%, 정밀도는 34.2%이고, 비용은 "항상 공격" 47.40에서 42.72로 9.9% 줄어듭니다. 상황별 교체율, 승률 비교, 한계는 [docs/RESULTS.md](docs/RESULTS.md)에 정리했고, 원본 수치는 [`report/분석 결과.txt`](report/분석%20결과.txt)에 있습니다.

## 폴더 구조

```
codes/switch_prediction.ipynb  분석 노트북 (데이터 점검 → 모델 5개 → 임계값 → 해석)
champions_switch.py            로그 파싱, 변수 만들기, 데이터 분할 (load_rows)
compare_features.py            변수 후보 비교 (시드 10개 반복 분할, 테스트 경기 제외)
final_report.py                보고서용 추가 분석과 그림 → report/
win_rate.py                    교체를 읽은 턴과 놓친 턴의 승률 비교 → report/승률 비교.txt
tests/                         파싱·정답 정의 단위 테스트
docs/RESULTS.md                결과 정리 (최종 보고서 요약)
data/champions/dex/            도감, 기술, 타입 상성표 (저장소에 포함)
data/champions_singles/        리플레이 원본 (직접 받아야 함, 아래 참고)
```

## 실행 방법

1. 환경 설치 (Python 3.12)
   ```bash
   pip install -r requirements.txt
   ```
2. 데이터 받기: Hugging Face 데이터셋 [`HolidayOugi/pokemon-showdown-replays`](https://huggingface.co/datasets/HolidayOugi/pokemon-showdown-replays)에서 `[Gen 9] CHAMPIONS BATTLE STADIUM SINGLES.parquet`을 받아 `data/champions_singles/bss.parquet`로 저장합니다. 이 프로젝트는 2026-10-05 커밋 버전을 썼습니다(자세한 내용은 [`data/champions_singles/README.md`](data/champions_singles/README.md)). 데이터셋에 라이선스가 명시돼 있지 않아서 이 저장소에는 넣지 않았습니다.
3. 노트북: `codes/` 폴더에서 `switch_prediction.ipynb`를 처음부터 실행합니다(약 2분).
4. 보고서용 추가 분석 (프로젝트 폴더에서)
   ```bash
   python final_report.py
   python win_rate.py
   ```
5. 테스트
   ```bash
   PYTHONPATH=. python -m unittest discover -s tests
   ```

## 평가 원칙

- 변수와 하이퍼파라미터는 검증 데이터로만 골랐고, 테스트 데이터는 노트북 10단계에서 한 번만 썼습니다.
- 같은 경기의 턴이 학습과 테스트에 섞이지 않도록 경기 단위로 나눴습니다.
- 변수는 실제 배틀에서 상대도 알 수 있는 정보만 썼습니다. 예를 들어 벤치 변수는 그 경기에서 이미 공개된 포켓몬만 봅니다.
