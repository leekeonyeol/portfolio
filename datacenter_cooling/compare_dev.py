# =====================================================================
#  연습 구간(7/1~7/24)에서 상대 고정선 고르기와 신호 견주기
# =====================================================================
# 출력(dev_result/): line_choice.csv(고정선별 표), rival.json(상대 가로 고른 고정선), dev_compare.csv(비교 표), dev_alarms.csv(경보 목록), dev_sensitivity.csv(밸브 90·95·98%, 지속 시간),
#       event_0705_check.csv(손으로 계산해 볼 12줄)
# 기준은 score.py의 값 그대로다. 여기서 바꿔 보는 것은 확인용이고 기준을 다시 고르지 않는다.
# 실행: python -X utf8 compare_dev.py
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as sc
from chiller_model import residual_signal

f = pd.read_parquet(HERE / "data/dev_minute/facility.parquet")
assert f.index.max() < pd.Timestamp("2021-07-25", tz="UTC")
w = f["water_supply_c"]
DROP, PEAK = pd.Timestamp("2021-07-05 23:57", tz="UTC"), pd.Timestamp("2021-07-06 00:37", tz="UTC")
fw = pd.read_csv(HERE / "data/dev_minute/chiller_forward.csv", index_col=0, parse_dates=True)
line_kw = json.load(open(HERE / "model/settings.json", encoding="utf-8"))["line_kw"]
model_on = residual_signal(fw["resid_kw"], fw["after_change"], line_kw)
D5 = pd.Timestamp("2021-07-05", tz="UTC")
DAYS = {"on_pct_0701_0719": ("2021-07-01", "2021-07-19"), "on_pct_0721_0724": ("2021-07-21", "2021-07-24")}


def on_table(on):
    """켜진 시간(조건이 맞은 분)과, 참고로 알림이 켜져 있던 분의 비율(%)."""
    out = {k: round(sc.on_pct(on[a:b]), 2) for k, (a, b) in DAYS.items()}
    return out | {k.replace("on_", "alarm_on_"): round(sc.on_pct(sc.held(on)[a:b]), 2) for k, (a, b) in DAYS.items()}


# ---- 상대 가: 한도를 지키고 두 기간 모두 켜진 시간이 1% 이하인 가장 낮은 고정선 ----
grid = []
for i in range(30, 55):
    on = sc.line_signal(f, i / 2)
    r = sc.evaluate(on, f)
    o = on_table(on)
    grid.append({"line_c": i / 2, "alarms": r["n"], "false": r["false"], "in_limit": r["in_limit"]} | o
                | {"pass": bool(r["in_limit"] and all(o[k] <= sc.ON_MAX for k in DAYS))})
grid = pd.DataFrame(grid)
grid.to_csv(HERE / "dev_result/line_choice.csv", index=False, encoding="utf-8-sig")
RIVAL = float(grid.loc[grid["pass"], "line_c"].min())
assert grid.loc[grid["line_c"] >= RIVAL, "pass"].all(), "고른 선보다 높은 선 가운데 조건을 못 지키는 것이 있다"
json.dump({"line_c": RIVAL}, open(HERE / "dev_result/rival.json", "w", encoding="utf-8"))
print("상대 가 고르기\n", grid[grid["line_c"].between(16.5, 20.5)].to_string(index=False), "\n고른 선:", RIVAL, "\n")


def row(name, on, hold, since=None):
    on, part = (on, f) if since is None else (on[on.index >= since], f[f.index >= since])
    r = sc.evaluate(on, part, hold)
    a = r["alarms"]
    hit = a[a["seen_0705"]]
    first = hit["alarm"].iloc[0] if len(hit) else None
    out = {"signal": name, "hold_min": hold, "days": round(r["days"]), "alarms": r["n"], "false": r["false"],
           "false_seen_0705": r["false_seen_0705"], "allowed": r["allowed"], "in_limit": r["in_limit"],
           "alarm_0705": first.strftime("%H:%M") if first is not None else "", "min_after_drop": (first - DROP) / sc.MIN if first is not None else None,
           "min_before_peak": (PEAK - first) / sc.MIN if first is not None else None} | on_table(on)
    return out, a.assign(signal=name, hold_min=hold)


sigs = [("직접 정한 규칙", sc.rule_signal(f), sc.HOLD), (f"상대 가: 고정선 {RIVAL}도", sc.line_signal(f, RIVAL), sc.HOLD),
        ("상대 나: 밸브 안 봄", sc.rule_signal(f, valve=None), sc.HOLD)]
sigs += [(f"고정선 {x:.0f}도", sc.line_signal(f, x), sc.HOLD) for x in sc.REF_LINES]
sigs += [("시설 경보선 27도", sc.line_signal(f, sc.EVENT_C), sc.HOLD),
         ("시설 경보(컬럼, 바로)", f["alm_water_supply_hot"] == 1, 0)]
rows, lists = [], []
for name, on, hold in sigs:
    for since in (None, D5):
        o, a = row(name, on, hold, since)
        rows.append(o)
        if since is None:
            lists.append(a)
o, a = row(f"냉동기 전력 모델(±{line_kw} kW)", model_on, sc.HOLD, D5)
rows.append(o), lists.append(a)
t = pd.DataFrame(rows)
t.to_csv(HERE / "dev_result/dev_compare.csv", index=False, encoding="utf-8-sig")
al = pd.concat(lists)
al.to_csv(HERE / "dev_result/dev_alarms.csv", index=False, encoding="utf-8-sig")
print(t.to_string(index=False), "\n\n", al[["signal", "alarm", "off", "verdict", "seen_0705"]].to_string(index=False))

s = []
water_only = sc.rule_signal(f, valve=None)
for name, on in [("직접 정한 규칙(밸브 95%)", sc.rule_signal(f)), ("밸브 90%", sc.rule_signal(f, valve=90)),
                 ("밸브 98%", sc.rule_signal(f, valve=98)), ("물 온도만(밸브 안 봄)", water_only)]:
    for hold in ((1, 5, 10) if name[0] in "직물" else (10,)):
        s.append(row(name, on, hold)[0])
s = pd.DataFrame(s)
s.to_csv(HERE / "dev_result/dev_sensitivity.csv", index=False, encoding="utf-8-sig")
print("\n확인용(기준은 바꾸지 않는다)\n", s.drop(columns=["days", "allowed"]).to_string(index=False))

f["over"] = (w - f["water_sp_c"]).round(2)
print("\n7/20 목표를 18→16도로 낮춘 직후\n", f.loc["2021-07-20 07:36":"2021-07-20 07:44", ["water_supply_c", "water_sp_c", "over", "valve_cmd_pct"]].round(2).to_string())
for v in (None, sc.VALVE):
    on = sc.rule_signal(f, valve=v)
    print("밸브 기준", v, "조건이 맞은 분(전체, 7/5 밤 밖):", int(on.sum()), [str(x)[5:16] for x in on.index[on] if not (sc.SEEN[0] <= x <= sc.SEEN[1])])
z = f.loc["2021-07-21":, "over"].dropna()
print("7/21~24: 1도 이상", f"{(z >= 1).mean():.1%}", "/ 2도 이상", f"{(z >= 2).mean():.1%}", "/ 최고", z.max())
e = f.loc["2021-07-06 00:12":"2021-07-06 00:23", ["water_supply_c", "water_sp_c", "valve_cmd_pct"]].round(1)
e.index = e.index.strftime("%Y-%m-%d %H:%M")
e.columns = ["물 온도(℃)", "목표(℃)", "밸브(%)"]
e.to_csv(HERE / "dev_result/event_0705_check.csv", encoding="utf-8-sig", index_label="시각(UTC)")
print("\n", e.to_string())
