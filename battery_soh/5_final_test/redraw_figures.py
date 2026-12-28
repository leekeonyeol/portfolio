# 그림만 다시 그린다. 저장한 예측과 점수 파일만 읽고, 모델과 38번 원본은 열지 않는다. 점수는 바뀌지 않는다.
# 왜: 채점 코드가 자동으로 붙인 제목이 λ=0과의 차이를 크게 보이게 했고, 막대 그림에서 글과 점이 겹쳤다.
# 실행: python -X utf8 redraw_figures.py
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_final as sf

p = pd.read_csv(os.path.join(HERE, "CS2_38_predictions.csv"))
t = pd.read_csv(os.path.join(HERE, "final_scores.csv"))
S = {m: float(t[(t.모델 == n) & t.시드.isin(["-", "평균"])].RMSE_전체.iloc[0]) for m, n in sf.NAMES.items()}
seeds = {m: t[(t.모델 == sf.NAMES[m]) & t.시드.isin(["0", "1", "2"])].RMSE_전체.tolist() for m in ("lambda0", "best")}
pred = {"base2": [p.base2_w50.values], **{m: [p[f"{m}_seed{i}"].values for i in sf.SEEDS] for m in seeds}}
sf.draw_lines(38, p.cycle.values + sf.AHEAD, p.SOH_50.values, pred, S, "38번: 고른 모델은 기준 2보다 낫지만 λ=0과는 차이가 거의 없다", os.path.join(HERE, "final_38.png"))

plt = sf.fig_setup()
fig, ax = plt.subplots(figsize=(12.5, 8.4), dpi=130)
lab = {"base1": "기준 1\n지금과 같다", "base2": "기준 2\n최근 기울기대로", "lambda0": "신경망 λ=0\n벌점 없음", "best": "고른 모델\nλ1=100, λ2=100"}
col = {"base1": "#d0d0d0", "base2": "#6f6f6f", "lambda0": "#6f6f6f", "best": "#257de0"}
ax.grid(axis="y", color="#e9e9e9", lw=1)
for i, m in enumerate(lab):
    ax.bar(i, S[m], width=0.56, color=col[m])
    ax.text(i, 0.75, f"{S[m]:.2f}%p", ha="center", va="center", fontsize=25, fontweight="bold", color="#191919" if m == "base1" else "white")
    for k, v in enumerate(seeds.get(m, [])):
        ax.scatter(i + (k - 1) * 0.16, v, s=80, color="white", edgecolor="#191919", linewidth=1.8, zorder=4)
for m, i in [("base2", 1), ("lambda0", 2)]:
    ax.plot([i + 0.28, 3.42], [S[m]] * 2, color="#444444", lw=1.6, ls=(0, (6, 4)), zorder=3)
ax.text(3.42, max(max(v) for v in seeds.values()) + 0.2, "점선 = 이겨야 할 두 상대의 오차\n두 점선보다 모두 낮으면 성공", ha="right", va="bottom", fontsize=16, color="#333333",
        bbox=dict(facecolor="white", edgecolor="none", pad=3))
ax.set_xticks(range(4), lab.values(), fontsize=18)
ax.set_ylabel("SOH 예측 오차, RMSE (%p)", labelpad=12)
ax.set_ylim(0, 6)
ax.set_xlim(-0.45, 3.45)
fig.suptitle("38번: 성공선은 넘었지만 λ=0과의 차이는 0.05%p뿐이다", x=0.085, y=0.975, ha="left", fontsize=22, fontweight="bold")
ax.set_title("38번 배터리 888줄, 막대가 낮을수록 좋다. 동그라미 = 시드 3개 각각의 오차(왼쪽부터 0, 1, 2), 막대 = 그 평균\n시드에 따라 2.1~4.8%p로 크게 흔들려서, 고른 모델이 λ=0보다 낫다고 말하기 어렵다",
             loc="left", fontsize=14.5, color="#555555", pad=12)
sf.clean_axes(ax)
fig.subplots_adjust(left=0.085, right=0.98, top=0.84, bottom=0.11)
fig.savefig(os.path.join(HERE, "final_bar.png"), facecolor="white")
