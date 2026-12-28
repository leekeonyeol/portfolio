# =====================================================================
#  시험 채점 뒤: 사건 그래프와 손계산용 표 (저장된 test_result/만 읽는다)
# =====================================================================
# 출력: figs/event_test.png, test_result/event_test_check.csv(정답은 넣지 않는다)
# 실행: python -X utf8 after_test.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, DARK, GRAY = "#257de0", "#555555", "#8a8a8a"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11})
m = pd.read_csv(HERE / "test_result/minutes.csv", index_col=0, parse_dates=True)
a = pd.read_csv(HERE / "test_result/alarms.csv", parse_dates=["alarm"])
t = lambda s: pd.Timestamp(f"2021-07-28 {s}", tz="UTC")
first = {k: g["alarm"].iloc[0] for k, g in a.groupby("signal")}
rule, line = first["직접 정한 규칙"], first["상대 가: 고정선 18.5도"]
hot = m.index[m["water_supply_c"] > 27][0]

# ---- 손계산용 표: 알림 앞 12분과 27도를 넘은 앞뒤 ----
c = pd.concat([m.loc[t("07:08"):t("07:19")], m.loc[t("14:15"):t("14:16")]])[["water_supply_c", "water_sp_c", "valve_cmd_pct"]].round(2)
c.index = c.index.strftime("%Y-%m-%d %H:%M")
c.columns = ["물 온도(℃)", "목표(℃)", "밸브(%)"]
c.to_csv(HERE / "test_result/event_test_check.csv", encoding="utf-8-sig", index_label="시각(UTC)")

# ---- 그래프 ----
fig, (L, R) = plt.subplots(1, 2, figsize=(14, 6), dpi=140, gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.13})
for ax, lo, hi in ((L, "05:00", "18:00"), (R, "06:50", "07:30")):
    d = m.loc[t(lo):t(hi)]
    ax.plot(d.index, d["water_supply_c"], color=BLUE, lw=2.4, zorder=3)
    ax.plot(d.index, d["water_sp_c"], color=DARK, lw=1.4, ls="--")
    ax.axhline(18.5, color=GRAY, lw=1.2)
    ax.axvline(rule, color=DARK, lw=1.6)
    ax.axvline(line, color=GRAY, lw=1.6, ls=":")
    ax.set_xlim(t(lo), t(hi))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_xlabel("시각 (UTC, 7/28)")
L.axhline(27, color=GRAY, lw=1.2)
L.set_ylim(14, 41)
L.set_ylabel("온도 (℃)")
L.text(t("07:40"), 27.3, "시설 경보선 27℃", color=DARK)
L.text(t("05:08"), 18.8, "고정선 18.5℃", color=DARK)
L.text(t("17:55"), 14.5, "목표 16℃", color=DARK, ha="right")
L.text(t("13:55"), 36.5, "물 온도\n(최고 38.6℃)", color=BLUE, ha="right", weight="bold")
L.text(t("07:30"), 38.2, f"두 알림이 켜짐\n(오른쪽에 크게)", color=DARK, va="center")
L.plot([hot], [m.loc[hot, "water_supply_c"]], "o", color=BLUE, ms=8, zorder=4)
L.annotate(f"{hot:%H:%M} 27℃를 넘음", (hot, m.loc[hot, "water_supply_c"]), (t("10:10"), 31), color=DARK,
           arrowprops={"arrowstyle": "-", "color": GRAY})
R.set_ylim(15.4, 21)
R.xaxis.set_major_locator(mdates.MinuteLocator(byminute=(0, 10, 20, 30, 50)))
R.text(rule - pd.Timedelta("1min"), 20.6, f"직접 정한 규칙\n{rule:%H:%M}", color=DARK, ha="right", va="top", weight="bold")
R.text(line + pd.Timedelta("0.6min"), 17.6, f"고정선\n18.5℃\n{line:%H:%M}", color=DARK, va="top")
R.text(t("06:51"), 18.57, "18.5℃", color=DARK)
R.text(t("07:04"), 15.68, "목표 16℃", color=DARK)
R.set_title("알림이 켜진 때 (확대)", loc="left", fontsize=11, color=DARK)
fig.suptitle("직접 정한 규칙과 18.5℃ 고정선은 3분 차이로 켜졌고, 27℃를 넘은 것은 약 7시간 뒤였다", x=0.125, y=0.97, ha="left", fontsize=15, weight="bold")
fig.text(0.125, 0.005, "사건 6시간보다 먼저 켜져 이어졌으므로 미리 정한 규칙에 따라 '판정 못 함'이다. 알림은 조건이 10분 이어진 때.  자료: CINECA M100 공개 데이터, 1분 평균",
         fontsize=9.5, color=GRAY)
fig.subplots_adjust(top=0.87, bottom=0.13)
fig.savefig(HERE / "figs/event_test.png")
print(c.to_string())
