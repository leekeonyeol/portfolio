# =====================================================================
#  CINECA M100 2021년 7월 — 연습 구간(7/1~7/24)의 기본 분포
# =====================================================================
# 입력: data/dev_minute/ (make_minute.py가 만든 것). 시험 구간은 읽지 않는다
# 출력(dev_result/): dev_describe.csv(범위·중앙값·왜도·빈 칸), dev_daily.csv(날짜별), dev_hourly.csv(현지 시각별),
#       dev_corr.csv(1시간 평균 Spearman, 설정 변경 전), figs/*.png
# 이상 신호 규칙의 탐지율이나 헛경보 수는 계산하지 않는다.
# 실행: python -X utf8 eda_dev.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 그리는 모드
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figs"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9",
                     "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True,
                     "text.color": "#191919", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, DARK, GRAY = "#257de0", "#555555", "#8a8a8a"   # 강조색은 파랑 하나
CHANGE = pd.Timestamp("2021-07-20 07:38", tz="UTC")   # 물 설정 18 → 16도로 바뀐 때

f = pd.read_parquet(HERE / "data/dev_minute/facility.parquet")
c = pd.read_parquet(HERE / "data/dev_minute/cdz.parquet")
assert f.index.max() < pd.Timestamp("2021-07-25", tz="UTC") and not f.index.duplicated().any()
# 응답한 서버가 900대보다 적은 분은 몇 대의 값이 전체처럼 보여서 쓰지 않는다 (전체 979대)
srv = ["server_in_med_c", "server_in_p95_c", "server_in_max_c"]
few = f["server_n"] < 900
f.loc[few, srv] = np.nan
f["water_over_c"] = f["water_supply_c"] - f["water_sp_c"]

print("서버 900대 미만이라 서버 온도를 비운 분:", int(few.sum()))
pct = [c_ for c_ in f if c_.endswith("_pct")]
assert f[pct].min().min() >= 0 and f[pct].max().max() <= 100 and (f["it_kw"].dropna() > 0).all()


def describe(d):
    t = d.describe(percentiles=[.01, .5, .99]).T
    t["skew"], t["empty"] = d.skew(), d.isna().sum()
    return t[["min", "1%", "50%", "mean", "99%", "max", "skew", "empty"]].round(2)


out = pd.concat({"시설": describe(f), **{u: describe(c.xs(u)) for u in c.index.unique("device")}})
out.to_csv(HERE / "dev_result/dev_describe.csv", encoding="utf-8-sig")
print(out.loc["시설"].to_string())

main = ["outdoor_c", "it_kw", "chiller_kw", "cdz_kw", "water_supply_c", "water_over_c", "valve_cmd_pct",
        "flow_m3h", "server_in_med_c", "server_in_p95_c"]
daily = f.groupby(f.index.date)[main].agg(["median", "max"]).round(1)
daily.columns = ["_".join(x) for x in daily.columns]
daily["empty_water"] = f["water_supply_c"].isna().groupby(f.index.date).sum()
daily.to_csv(HERE / "dev_result/dev_daily.csv", encoding="utf-8-sig")
hourly = f.groupby(f.index.tz_convert("Europe/Rome").hour)[main].median().round(1)
hourly.to_csv(HERE / "dev_result/dev_hourly.csv", encoding="utf-8-sig", index_label="local_hour")
before = f[f.index < CHANGE]
corr = before[main].resample("1h").mean().corr("spearman").round(2)
corr.to_csv(HERE / "dev_result/dev_corr.csv", encoding="utf-8-sig")
print("\n설정 변경 전 1시간 평균 Spearman\n", corr.to_string())
for name, d in (("변경 전 7/1~7/20 07:37", before), ("변경 뒤 7/20 07:38~7/24", f[f.index >= CHANGE])):
    x = d["water_over_c"].dropna()
    print(f"\n{name}: 물 온도 - 설정값, ±0.1도 안 {(x.abs() <= .1001).mean():.1%}, 분위수",
          x.quantile([.01, .5, .95, .99, 1]).round(2).to_dict(),
          "/ 밸브 95% 이상인 분", f"{(d['valve_cmd_pct'].dropna() >= 95).mean():.1%}")
al = [k for k in f if k.startswith("alm_")]
print("\n경보가 켜진 분:", f[al].sum().astype(int).to_dict())
print(f.index[f["alm_any"] == 1].tolist())
gap = f["water_supply_c"].isna()
print("\n물 온도가 빈 구간:", [(str(g.index[0]), len(g)) for _, g in gap[gap].groupby((~gap).cumsum()[gap])])
ev = f.loc["2021-07-05 23:50":"2021-07-06 01:00", ["it_kw", "chiller_kw", "cdz_kw", "valve_cmd_pct",
                                                      "water_supply_c", "server_in_med_c", "server_in_p95_c"]]
print("\n7/5 밤 사건 (UTC)\n", ev.round(1).iloc[::3].to_string())


def panel(ax, title, unit):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_ylabel(unit)


h = f.resample("1h").mean()
fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1, 1]})
panel(ax[0], "냉수 공급 온도는 설정값을 따라가다가, 7/21부터 자주 설정값 위로 벗어난다", "℃")
ax[0].plot(h.index, h["water_supply_c"], color=BLUE, lw=2)
ax[0].step(f.index, f["water_sp_c"], color=GRAY, lw=1.5, ls="--")
ax[0].text(h.index[2], 18.3, "물 온도(1시간 평균)", color="#191919")
ax[0].text(pd.Timestamp("2021-07-21 06:00", tz="UTC"), 15.1, "설정값(점선)", color="#191919")
ax[0].set_ylim(14.8, 23)
ax[0].annotate("7/5 밤 냉동기 전력 급감\n1분 값 최고 23.3℃", xy=(pd.Timestamp("2021-07-06 00:30", tz="UTC"), 21),
               xytext=(pd.Timestamp("2021-07-07 06:00", tz="UTC"), 21), va="center",
               arrowprops={"arrowstyle": "-", "color": GRAY})
ax[0].text(CHANGE, 21.6, " 7/20 설정값\n 18→16℃", ha="left")
panel(ax[1], "그 뒤로 밸브 명령이 자주 한계(100%) 가까이 올라간다", "밸브 명령 %")
ax[1].plot(h.index, h["valve_cmd_pct"], color=BLUE, lw=2)
ax[1].set_ylim(0, 105)
panel(ax[2], "7/18과 7/23~24에는 IT 전력도 함께 올랐다", "kW")
ax[2].plot(h.index, h["it_kw"], color=GRAY, lw=2)
ax[2].plot(h.index, h["chiller_kw"], color=BLUE, lw=2)
ax[2].text(h.index[60], 960, "IT 전력"), ax[2].text(h.index[60], 470, "냉동기 전력")
ax[2].set_ylim(0, 1300)
panel(ax[3], "외기 온도는 낮에 33~36℃까지 오르는 날이 여러 번 있었다", "℃")
ax[3].plot(h.index, h["outdoor_c"], color=BLUE, lw=2)
for a in ax:
    a.axvline(CHANGE, color=GRAY, lw=1)
ax[3].xaxis.set_major_locator(mdates.DayLocator(interval=2))
ax[3].xaxis.set_major_formatter(mdates.DateFormatter("7/%d", tz="UTC"))
ax[3].set_xlabel("2021년 7월 (UTC, 현지보다 2시간 늦다)")
fig.tight_layout()
fig.savefig(FIG / "dev_overview.png", dpi=150)

e = f.loc["2021-07-05 23:40":"2021-07-06 01:20"]
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
panel(ax[0], "① 냉동기 전력이 먼저 떨어졌다 (302 → 133 kW, 23:57)", "kW")
for k, col, lab, y in (("it_kw", DARK, "IT 전력", 920), ("chiller_kw", BLUE, "냉동기 전력", 345),
                       ("cdz_kw", GRAY, "공조기 6대 전력", 50)):
    ax[0].plot(e.index, e[k], color=col, lw=2)
    ax[0].text(e.index[1], y, lab)
ax[0].set_ylim(0, 1050)
panel(ax[1], "② 밸브 명령이 9분 만에 95%를 넘었다", "밸브 명령 %")
ax[1].plot(e.index, e["valve_cmd_pct"], color=BLUE, lw=2)
ax[1].set_ylim(0, 105)
panel(ax[2], "③ 그래도 물 온도는 40분 동안 18 → 23.3℃로 올랐다", "℃")
ax[2].plot(e.index, e["water_supply_c"], color=BLUE, lw=2)
ax[2].plot(e.index, e["water_sp_c"], color=GRAY, lw=1.5, ls="--")
ax[2].text(e.index[1], 17.1, "설정값(점선)")
ax[2].set_ylim(16, 24)
for a in ax:
    a.axvline(pd.Timestamp("2021-07-05 23:57", tz="UTC"), color=GRAY, lw=1)
ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz="UTC"))
ax[2].set_xlabel("2021-07-05 밤 ~ 07-06 새벽 (UTC)")
fig.tight_layout()
fig.savefig(FIG / "event_0705.png", dpi=150)
