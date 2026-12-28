# 배터리 수명 예측: 50사이클 뒤 건강도를 물리 규칙과 함께 맞히기

**결론: 물리 규칙을 넣어도 예측 오차는 거의 같았다(3.09 → 3.04%p). 대신 "용량이 다시 늘어난다"고 거꾸로 답한 비율이 14.1%에서 5.4%로 줄었다.** 시험에 쓴 배터리는 1개다.

- **무엇을**: 충전·방전 기록으로 50사이클 뒤의 배터리 건강도(SOH, 정격 용량 1.1Ah에 대한 지금 용량의 비율)를 예측했다.
- **왜**: 배터리는 쓸수록 닳는데, 데이터만 배운 모델은 용량이 늘어난다는 답을 내기도 한다. 어기면 벌점을 주는 물리 규칙을 넣으면 이런 답이 줄어드는지 보았다.
- **데이터**: 메릴랜드대 CALCE 연구소가 공개한 실제 셀 시험 기록 4개(CS2_35~38). 직접 잰 것이 아니다.
- 조별 과제로 한 프로젝트다. 코드는 AI 도구(Claude Code)로 만들었고, 모델이 지킬 물리 규칙 두 가지는 직접 정했다.

![38번 예측](5_final_test/final_38.png)

## 직접 정한 물리 규칙 두 가지
| 규칙 | 뜻 | 봐주는 폭 |
|---|---|---|
| 용량은 늘지 않는다 | 다음 사이클의 예측 용량이 앞 사이클보다 커지면 벌점 | 0.93%p |
| 저항은 줄지 않는다 | 다음 사이클의 예측 저항이 앞 사이클보다 작아지면 벌점 | 0.0023Ω |

실제 배터리도 며칠 쉬고 나면 용량이 잠깐 늘기도 한다. 그래서 학습용 배터리에서 파일이 바뀌는 자리에 늘어난 폭의 중앙값까지는 벌점을 주지 않았다.

## 방법
배터리 단위로 나눴다. 이웃한 사이클은 정답이 거의 같아서 섞어 나누면 점수가 부풀려진다.

| 배터리 | 쓰임 |
|---|---|
| 36, 37번 | 학습(1,840줄). 정규화 값과 봐주는 폭도 여기서만 구했다 |
| 35번 | 벌점 세기(λ)와 학습을 멈출 때 고르기 |
| 38번 | 마지막에 **한 번만** 채점(888줄) |

| 순서 | 폴더 | 하는 일 |
|---|---|---|
| 1 | [`1_features`](1_features) | 사이클마다 용량, 저항, 충전 시간 등 특징 12개 뽑기 |
| 2 | [`2_dataset`](2_dataset) | 정답(50사이클 뒤 건강도) 붙이기 |
| 3 | [`3_baseline`](3_baseline) | 학습 없는 단순 예측 2개. 신경망이 이보다 못하면 쓸모없다 |
| 4 | [`4_pinn`](4_pinn) | 벌점을 넣은 신경망(numpy, 12-32-32-2). 벌점 세기 36조합 × 시드 3개 |
| 5 | [`5_final_test`](5_final_test) | 38번 마지막 채점 |

벌점 세기는 35번에서 오차가 가장 작은 λ1 = λ2 = 100을 골랐다. 후보의 끝값이라 더 큰 값이 나을지는 모른다.

## 결과 (38번, 오차는 RMSE %p, 낮을수록 좋다)
| 모델 | 전체 | 건강도 80% 이상 | 80% 미만 | 35번(고를 때 씀) |
|---|---|---|---|---|
| 단순 1: 지금과 같다 | 5.48 | 2.02 | 9.06 | 6.34 |
| 단순 2: 최근 50사이클 기울기대로 | 3.70 | **1.77** | 5.90 | 4.46 |
| 신경망, 규칙 없음 | 3.09 | 2.89 | **3.12** | 2.98 |
| 신경망, 규칙 있음 | **3.04** | 2.84 | 3.15 | 2.69 |

신경망 점수는 시드 3개의 평균이다.

| 거꾸로 답한 비율 (이웃한 두 사이클 중 봐주는 폭을 넘은 것) | 규칙 없음 | 규칙 있음 | 실제 데이터 |
|---|---|---|---|
| 용량이 늘어난다고 답함 | 14.1% | **5.4%** | 4.0% |
| 저항이 줄어든다고 답함 | 1.7% | 0.7% | 7.9% |

![오차 비교](5_final_test/final_bar.png)

- **규칙이 오차를 줄였다고 말할 수 없다.** 차이는 0.05%p이고, 시드 3개 중 1개에서만 규칙이 있는 쪽이 나았다(4.75→2.10, 2.34→4.35, 2.17→2.66).
- **규칙이 바꾼 것은 답의 모양이다.** 용량이 거꾸로 늘어난다는 답이 줄어 실제 데이터의 비율에 가까워졌다. 저항은 실제 데이터가 규칙을 더 자주 어겼으므로(7.9%) 좋아졌다고 보지 않는다.
- **신경망이 늘 낫지는 않다.** 단순 2보다 전체 오차는 작지만, 건강도 80% 이상에서는 단순 2가 더 정확했다. 이긴 것은 많이 닳은 뒤의 구간 덕분이다.

## 한계
- 시험 배터리가 1개다. 네 셀 모두 같은 종류이고 같은 때 시험했으므로 다른 배터리에서도 이만큼 맞는다고 말할 수 없다.
- 38번은 저항이 갑자기 튄 구간이 있어 888줄 중 108줄의 입력이 학습 범위 밖이다. 이 108줄의 오차는 규칙 없음 5.68, 있음 6.25%p로 크다.
- 네 배터리가 모두 2010-12-20에 시작한 기록 근처부터 급히 닳는다. 시험 환경이 바뀌었을 수 있지만 확인하지 못했다.
- 38번의 건강도 요약값(첫 값, 마지막 값, 80% 아래로 내려간 때)은 채점 전에 데이터 점검을 하며 보았다. 예측이나 오차를 미리 계산하지는 않았다.
- 38번은 이미 열어 보았으므로, 이 결과를 보고 고친 모델은 새 배터리로 시험해야 한다.

## 다시 돌리는 법
Python 3.14, numpy 2.4, pandas 3.0, matplotlib 3.11에서 돌렸다. 그림 글꼴은 맑은 고딕이다.

**데이터는 이 저장소에 없다.** CALCE의 이용 조건은 비상업·교육·개인 용도이고 재배포를 허락하는 문구를 찾지 못해, 원본은 물론 사이클별로 계산한 표도 올리지 않았다.

1. [CALCE Battery Data](https://calce.umd.edu/battery-data)의 CS2 Battery에서 CS2_35, 36, 37, 38을 받는다.
2. 배터리마다 xlsx의 측정 시트를 날짜 순으로 이어 붙여 `CS2_35_clean.csv`처럼 저장한다.
   - 열: `source_file`(xlsx 파일 이름), `Cycle_Index`, `Step_Index`, `Data_Point`, `Test_Time(s)`, `Step_Time(s)`, `Current(A)`, `Voltage(V)`, `Charge_Capacity(Ah)`, `Discharge_Capacity(Ah)`, `Internal_Resistance(Ohm)`, `Date_Time`
   - 파일 맨 앞의 저항 0은 같은 파일의 다음 값으로 채웠다. 38번은 내용이 같은 파일 하나(2_10_11 = 2_4_11, 5,552행)를 뺐다.
3. 차례로 돌린다. 출력이 이미 있으면 덮어쓰지 않고 멈추므로, 폴더를 복사해 복사본의 결과 파일(csv, png, `models/`)을 지우고 돌린다.
```
python -X utf8 1_features/make_features.py <csv 폴더> 35 36 37 38
python -X utf8 2_dataset/make_dataset.py 1_features 35 36 37 38
python -X utf8 3_baseline/make_baseline.py 2_dataset 35 36 37
python -X utf8 4_pinn/train_pinn.py prep  --work <임시 폴더>
python -X utf8 4_pinn/train_pinn.py train --work <임시 폴더> --seeds 0      # 시드 1, 2도
python -X utf8 4_pinn/train_pinn.py pick  --work <임시 폴더>                # 끝값에 걸리면 더 돌릴 조합을 알려 준다
python -X utf8 4_pinn/train_pinn.py save  --work <임시 폴더>
python -X utf8 5_final_test/score_final.py 35 --out <임시 폴더>             # 35번으로 채점 연습
```
38번은 `--final-test`를 붙여야만 읽는다. `4_pinn/models/`에는 채점에 쓴 가중치(시드 3개씩, 각 14KB)가 들어 있다. `redraw_figures.py`는 38번 예측 표가 있어야 돌아간다.

공개하면서 코드의 주석과 폴더 이름만 고쳤고 계산은 바꾸지 않았다.

## 출처
데이터: CALCE Battery Research Group, University of Maryland, [Battery Data](https://calce.umd.edu/battery-data) ([이용 조건](https://calce.umd.edu/terms-use))
- W. He, N. Williard, M. Osterman, M. Pecht, "Prognostics of lithium-ion batteries based on Dempster–Shafer theory and the Bayesian Monte Carlo method", *Journal of Power Sources* 196(23), 10314–10321, 2011.
- Y. Xing, E. W. M. Ma, K.-L. Tsui, M. Pecht, "An ensemble model for predicting the remaining useful performance of lithium-ion batteries", *Microelectronics Reliability* 53(6), 811–820, 2013.
- N. Williard, W. He, M. Osterman, M. Pecht, "Comparative Analysis of Features for Determining State of Health in Lithium-Ion Batteries", *International Journal of Prognostics and Health Management* 4, 1–7, 2013.
