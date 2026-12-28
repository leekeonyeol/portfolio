# =====================================================================
#  지점별 오차 그림: summary_val_test.csv(집계 표)만 읽는다. 원본 데이터가 없어도 돌아간다
# =====================================================================
# 실행: python -X utf8 plot_summary.py   -> figs/test_mae.png
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 12})
t = pd.read_csv(os.path.join(HERE, "summary_val_test.csv"), encoding="utf-8-sig")
t = t[(t.part == "test") & (t.n_rows > 0)].reset_index(drop=True)   # 지점 1은 측정이 96% 비어 평가 불가
assert len(t) == 8 and (t.mae_hgb > t.mae_persist).all()
x = np.arange(len(t))
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x - 0.2, t.mae_persist, 0.38, color="#9a9a9a")
ax.bar(x + 0.2, t.mae_hgb, 0.38, color="#1f77d0")
for i, r in t.iterrows():
    ax.text(i - 0.2, r.mae_persist + 0.006, f"{r.mae_persist:.3f}", ha="center", fontsize=10, color="#555555")
    ax.text(i + 0.2, r.mae_hgb + 0.006, f"{r.mae_hgb:.3f}", ha="center", fontsize=10, color="#1f77d0")
ax.set_xticks(x, [f"지점 {p}" for p in t.point])
ax.set_ylabel("평균 절대 오차 (mm)")
ax.set_ylim(0, 0.66)
ax.spines[["top", "right"]].set_visible(False)
ax.text(0.0, 0.62, "회색: 지금 값이 60초 뒤에도 그대로라고 답함", color="#555555", fontsize=12)
ax.text(0.0, 0.575, "파랑: 학습한 모델", color="#1f77d0", fontsize=12, weight="bold")
fig.suptitle("평가한 8개 지점 모두, 학습한 모델이 '지금 값 그대로'보다 더 틀렸다", x=0.07, ha="left", fontsize=15, weight="bold")
fig.text(0.07, 0.015, "시험 구간(같은 날 뒤쪽 47분), 60초 뒤 예측. 자료: Liveline 연속 생산 라인(유리공정이 아님)", fontsize=10, color="#666666")
fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.14)
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figs", "test_mae.png"), dpi=130)
