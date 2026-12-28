# =====================================================================
#  시험 구간(7/25~7/31) 채점 — 한 번만 돌린다
# =====================================================================
# 하는 일: 잠근 구간의 1분 표 만들기 → 신호·예측 → 판정 → 조건까지 파일로 저장
# 열기 전에 파일 지문을 pretest_hashes.txt와 견주고, 다르면 열지 않고 멈춘다.
# test_result 폴더가 있으면 멈춘다. 그 뒤의 검수와 그림은 이 폴더의 파일만 읽는다. 출력(test_result/):
#   opened.txt 연 시각 / summary.txt 사람이 읽는 요약 / verdict.json 판정·문장·조건·지문
#   signals.csv 신호별 건수와 켜진 시간 / alarms.csv 켜진·꺼진 시각(60분 안은 묶음) / on_spans.csv 묶기 전 켜진 구간
#   leads.csv 사건마다 몇 분 먼저 / events.csv 사건 시각 / event_minutes.csv 사건 앞 12시간~끝 24시간 1분 표
#   event_power.csv 사건 앞뒤 IT 전력 / daily.csv 날짜별 요약 / setpoint_changes.csv 설정값이 바뀐 때
#   minutes.csv 7일 전체 1분 표(시설 컬럼 전부, 공조기 6대 평균, 예측, 신호)
# 순서: ① run_test.py --hashes        지문 저장. 시험 자료는 열지 않는다. 파일을 고치면 다시 한다
#       ② run_test.py --final-test    채점. 한 번만
#       (python -X utf8 을 앞에 붙인다)
# 연습: 다른 폴더에 복사한 자료로만 → run_test.py --rehearse <복사본 폴더>
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as sc
from chiller_model import after_change, features, residual_signal

HASHED = ["README.md", "make_minute.py", "score.py", "test_score.py", "chiller_model.py", "compare_dev.py", "run_test.py", "dev_result/dev_compare.csv", "dev_result/rival.json",
          "model/chiller_model.joblib", "model/settings.json", "data/dev_minute/facility.parquet", "data/dev_minute/cdz.parquet"]
HASH_FILE = HERE / "pretest_hashes.txt"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hashes():
    return "".join(f"{sha(HERE / p)}  {p}\n" for p in HASHED)


if sys.argv[1:] == ["--hashes"]:
    HASH_FILE.write_text(hashes(), encoding="utf-8", newline="\n")
    print(f"지문 {len(HASHED)}개를 pretest_hashes.txt에 저장했다. 시험 자료는 열지 않았다")
    raise SystemExit
if sys.argv[1:2] == ["--rehearse"]:
    ROOT = Path(sys.argv[2]).resolve()
    assert ROOT != HERE and HERE not in ROOT.parents, "연습은 다른 폴더의 복사본으로만 한다"
    MODE = "연습(복사본, 가짜 시험 구간)"
elif sys.argv[1:] == ["--final-test"]:
    ROOT, MODE = HERE, "시험 구간 채점"
else:
    raise SystemExit("시험 구간은 잠겨 있다. 기준을 모두 정한 뒤 --final-test로 한 번만 돌린다")
START = pd.Timestamp("2021-07-25", tz="UTC")
OUT, DATA = ROOT / "test_result", ROOT / "data"
if OUT.exists():
    raise SystemExit("test_result가 이미 있다. 채점은 한 번만 한다. 저장된 파일을 읽어라")

# 시험 자료를 열기 전에 필요한 것이 다 있는지 먼저 본다
settings = json.load(open(HERE / "model/settings.json", encoding="utf-8"))
model = joblib.load(HERE / "model/chiller_model.joblib")
RIVAL = json.load(open(HERE / "dev_result/rival.json", encoding="utf-8"))["line_c"]
dev_row = pd.read_csv(HERE / "dev_result/dev_compare.csv").sort_values("days").groupby("signal").last()   # 24일 줄, 모델은 20일 줄
dev_false = dev_row["false"]
OUT_OF_RANGE_MAX = 5.0     # 배운 범위를 벗어난 분이 이보다 많으면 모델은 "참고"로만 쓴다(%)
dev = pd.read_parquet(DATA / "dev_minute/facility.parquet")
dev_cdz = pd.read_parquet(DATA / "dev_minute/cdz.parquet")
assert dev.index.max() < START and (DATA / "test_locked").is_dir()

now = hashes()
if MODE == "시험 구간 채점":
    saved = HASH_FILE.read_text(encoding="utf-8") if HASH_FILE.exists() else ""
    if saved != now:
        diff = [line.split("  ")[1] for line in now.splitlines() if line not in saved.splitlines()]
        raise SystemExit(f"지문이 pretest_hashes.txt와 다르다. 시험 자료는 열지 않았다. 다른 파일: {diff or '목록이 다름'}")

OUT.mkdir()
(OUT / "pretest_hashes.txt").write_text(now, encoding="utf-8", newline="\n")
(OUT / "opened.txt").write_text(f"{MODE}\n연 때: {pd.Timestamp.now('Asia/Seoul'):%Y-%m-%d %H:%M:%S} (한국 시각)\n열람 1회\n", encoding="utf-8")
if not (DATA / "test_locked_minute").exists():
    subprocess.run([sys.executable, "-I", "-X", "utf8", str(ROOT / "make_minute.py"), "test_locked", "--final-test"],
                   check=True, stdout=open(OUT / "minute_log.txt", "w", encoding="utf-8"))
test = pd.read_parquet(DATA / "test_locked_minute/facility.parquet")
test_cdz = pd.read_parquet(DATA / "test_locked_minute/cdz.parquet")
assert test.index.min() == START

# 앞 구간은 10분·60분 이어짐을 보는 데만 붙인다
tail = dev.index.max() - pd.Timedelta("1D")
f = pd.concat([dev[dev.index > tail], test])
cdz = pd.concat([dev_cdz[dev_cdz.index.get_level_values("minute") > tail], test_cdz])
w = f["water_supply_c"]
x = features(f)
ok = x.notna().all(axis=1)
pred = pd.Series(np.nan, index=f.index)
pred[ok] = model.predict(x[ok])
resid, mask = f["chiller_kw"] - pred, after_change(f, cdz)

RULE, MODEL = "직접 정한 규칙", f"냉동기 전력 모델(±{settings['line_kw']} kW)"
GA, NA = f"상대 가: 고정선 {RIVAL}도", "상대 나: 밸브 안 봄"
signals = {RULE: (sc.rule_signal(f), sc.HOLD), GA: (sc.line_signal(f, RIVAL), sc.HOLD), NA: (sc.rule_signal(f, valve=None), sc.HOLD)}
signals |= {f"고정선 {v:.0f}도": (sc.line_signal(f, v), sc.HOLD) for v in sc.REF_LINES}
signals |= {"시설 경보선 27도": (sc.line_signal(f, sc.EVENT_C), sc.HOLD),
            "시설 경보(컬럼, 바로)": (f["alm_water_supply_hot"] == 1, 0),
            MODEL: (residual_signal(resid, mask, settings["line_kw"]), sc.HOLD)}
res = {k: sc.evaluate(on, f, hold, START) for k, (on, hold) in signals.items()}
events = res[RULE]["events"]
in_test = pd.Series(f.index >= START, index=f.index)
away = sc.outside(f.index, events) & in_test
away27 = sc.outside(f.index, events, first_def=True) & in_test       # 처음 정의: 사건 끝을 27도 이하로 내려온 때로 잡는다


def save(d, name, index=False):
    d.to_csv(OUT / name, index=index, encoding="utf-8-sig")


# ---- 7일 전체 1분 표 ----
full = f[in_test].copy()
per = test_cdz.groupby(level="minute")
for c in ("supply_c", "return_c", "return_sp_c", "supply_sp_c", "comp_pct", "fan_pct"):
    full["cdz_mean_" + c] = per[c].mean()
full["cdz_max_return_c"] = per["return_c"].max()
full["over_target_c"] = (full["water_supply_c"] - full["water_sp_c"]).round(3)
full["chiller_pred_kw"], full["chiller_resid_kw"], full["after_change"] = pred[in_test], resid[in_test], mask[in_test]
for k, (on, hold) in signals.items():
    full["조건: " + k] = on[in_test].astype(int)
    full["알림: " + k] = sc.held(on, hold)[in_test].astype(int)
save(full.round(3), "minutes.csv", index=True)

# ---- 켜진·꺼진 시각 ----
alarms = pd.concat([r["alarms"].assign(signal=k) for k, r in res.items()])
save(alarms, "alarms.csv")
spans = [{"signal": k, "condition_from": f.index[0] + int(a) * sc.MIN, "alarm": f.index[0] + int(a + hold) * sc.MIN, "off": f.index[0] + int(b) * sc.MIN}
         for k, (on, hold) in signals.items() for a, b in sc._runs(on) if b - a >= hold]
spans = pd.DataFrame(spans, columns=["signal", "condition_from", "alarm", "off"])
save(spans[spans["off"] > START], "on_spans.csv")
leads = pd.concat([r["leads"].assign(signal=k) for k, r in res.items()])
save(leads, "leads.csv")

# ---- 목표 온도·밸브·전력 요약 ----
g = full.groupby(full.index.date)
save(pd.DataFrame({"water_min": g["water_supply_c"].min(), "water_median": g["water_supply_c"].median(), "water_max": g["water_supply_c"].max(),
                   "target_min": g["water_sp_c"].min(), "target_max": g["water_sp_c"].max(), "valve_median": g["valve_cmd_pct"].median(),
                   "valve_95_pct_of_time": g["valve_cmd_pct"].apply(lambda v: (v >= sc.VALVE).mean() * 100),
                   "over_target_median": g["over_target_c"].median(), "over_target_max": g["over_target_c"].max(),
                   "it_median": g["it_kw"].median(), "it_min": g["it_kw"].min(), "it_max": g["it_kw"].max(),
                   "chiller_median": g["chiller_kw"].median(), "outdoor_max": g["outdoor_c"].max(),
                   "water_blank_min": g["water_supply_c"].apply(lambda v: v.isna().sum())}).round(2), "daily.csv", index=True)
sps = pd.concat([f["water_sp_c"].rename("water_sp_c"), cdz["return_sp_c"].unstack("device").add_suffix("_return_sp_c")], axis=1).ffill()
chg = [{"minute": t, "item": c, "from": a, "to": b} for c in sps for t, a, b in zip(sps.index[1:], sps[c].iloc[:-1], sps[c].iloc[1:])
       if t >= START and abs(b - a) > 0.05]
save(pd.DataFrame(chg, columns=["minute", "item", "from", "to"]).sort_values("minute"), "setpoint_changes.csv")

# ---- 사건 앞뒤 ----
H = pd.Timedelta("1h")
BASE = ["water_supply_c", "water_sp_c", "over_target_c", "valve_cmd_pct", "it_kw", "chiller_kw", "outdoor_c"]
near, power = [], []
for i, (s, off, _) in enumerate(events, 1):
    part = full.loc[s - 12 * H:off + 24 * H].round(3)
    near.append(part[BASE + [c for c in part if c not in BASE]].assign(event_no=i, min_from_event=((part.index - s) / sc.MIN).astype(int)))
    before = full.loc[s - 24 * H:s - 6 * H, "it_kw"].median()
    for name, a, b in [("사건 24~6시간 전", s - 24 * H, s - 6 * H), ("6시간 전~사건", s - 6 * H, s), ("사건 중", s, off)] + [
            (f"끝나고 {x}~{y}시간", off + x * H, off + y * H) for x, y in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24), (24, 48))]:
        v = full.loc[(full.index >= a) & (full.index < b), ["it_kw", "chiller_kw", "water_supply_c", "outdoor_c"]]
        power.append({"event_no": i, "when": name, "from": a, "to": b, "minutes": int(v["it_kw"].notna().sum()), "it_median": v["it_kw"].median(),
                      "it_min": v["it_kw"].min(), "it_vs_before_pct": (v["it_kw"].median() / before - 1) * 100,
                      "chiller_median": v["chiller_kw"].median(), "water_max": v["water_supply_c"].max(), "outdoor_median": v["outdoor_c"].median()})
save(pd.concat(near) if near else pd.DataFrame(columns=BASE), "event_minutes.csv", index=True)
power = pd.DataFrame(power)
num = power.select_dtypes("number").columns
power[num] = power[num].round(2)
save(power, "event_power.csv")
ev = pd.DataFrame([{"event_no": i, "start": s, "end": off, "cooled": cool, "minutes": int((off - s) / sc.MIN), "water_max": full.loc[s:off, "water_supply_c"].max(),
                    "water_max_at": full.loc[s:off, "water_supply_c"].idxmax(), "target_at_start": full.loc[s, "water_sp_c"],
                    "blank_min_6h_before": int(full.loc[s - 6 * H:s, ["water_supply_c", "water_sp_c", "valve_cmd_pct"]].isna().any(axis=1).sum()),
                    "facility_alarm_first": full.loc[s - 6 * H:off].query("alm_water_supply_hot == 1").index.min()} for i, (s, off, cool) in enumerate(events, 1)])
save(ev, "events.csv")

# ---- 신호별 표와 판정 ----
first = {k: r["leads"].iloc[0] if events else None for k, r in res.items()}
table = pd.DataFrame([{"signal": k, "시험 경보": r["n"], "시험 헛경보": r["false"], "시험 켜진 시간%": round(sc.on_pct(signals[k][0], away), 3),
                       "27도 기준으로 끝을 잡은 켜진 시간%": round(sc.on_pct(signals[k][0], away27), 3),
                       "시험 알림 켜진 시간%": round(sc.on_pct(sc.held(*signals[k]), away), 2),
                       "사건까지 넣은 켜진 시간%": round(sc.on_pct(signals[k][0], in_test), 2),
                       "연습 헛경보": int(dev_false[k]), "연습 일수": int(dev_row["days"][k]),
                       "먼저 알린 분(첫 사건)": first[k]["lead_min"] if events else np.nan, "첫 사건": first[k]["note"] if events else "사건 없음",
                       "사건 때 켜져 있었나": first[k]["on_at_event"] if events else None,
                       "그 경보가 켜진 때": first[k]["on_since"] if events else None} for k, r in res.items()])
save(table, "signals.csv")
mine = table.set_index("signal").loc[RULE]
rule_on = [sc.on_pct(signals[RULE][0], k) for k in (away, away27)]      # 바꾼 정의(판정에 쓴다), 처음 정의(나란히 적기만 한다)


def against(rival, line=None):
    if not events:
        return {"verdict": "사건 없음", "sentence": sc.NO_EVENT}
    a, b = first[RULE], first[rival]
    v = sc.versus(a["lead_min"], a["note"], dev_false[RULE], b["lead_min"], b["note"], dev_false[rival])
    d = a["lead_min"] - b["lead_min"]
    return {"verdict": v, "lead_diff_min": None if pd.isna(d) else float(d), "near_edge(4~6분)": sc.near_edge(a["lead_min"], b["lead_min"]),
            "sentence": sc.sentence(v, a, b, line, int(mine["시험 헛경보"]), rule_on[0])}


main = {GA: against(GA, RIVAL), NA: against(NA)}
ref = {k: against(k)["verdict"] for k in signals if k not in (RULE, GA, NA)}
tail_note = sc.lower_line_tail(main[GA]["verdict"], ref["고정선 20도"], ref["고정선 22도"])
if tail_note:
    main[GA]["sentence"] += " " + tail_note
useful = sc.useful(main[GA]["verdict"], main[NA]["verdict"], mine["시험 헛경보"], rule_on[0])
useful_by_def = [sc.useful(main[GA]["verdict"], main[NA]["verdict"], mine["시험 헛경보"], v) for v in rule_on]

# ---- 모델이 배운 범위를 벗어난 시간 ----
lo_hi = settings["train_range"]
out = pd.DataFrame({c: (x[c] < a) | (x[c] > b) for c, (a, b) in lo_hi.items()})
rng = {c: round(float(out.loc[in_test, c].mean() * 100), 1) for c in lo_hi} | {"하나라도": round(float(out[in_test].any(axis=1).mean() * 100), 1)}
if events:
    pre = (f.index >= events[0][0] - 6 * H) & (f.index < events[0][0])
    rng["첫 사건 앞 6시간, 하나라도"] = round(float(out[pre].any(axis=1).mean() * 100), 1)
model_use = "참고로만(배운 범위를 많이 벗어남)" if max(rng["하나라도"], rng.get("첫 사건 앞 6시간, 하나라도", 0)) > OUT_OF_RANGE_MAX else "배운 범위 안(그래도 판정 밖)"


def git(*a):
    r = subprocess.run(["git", "--no-optional-locks", *a], cwd=HERE, capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip()


record = {"mode": MODE, "main": main, "쓸모 있다고 쓸 수 있나": useful, "rule_test_false": int(mine["시험 헛경보"]),
          "rule_test_on_pct": dict(zip(("바꾼 정의", "처음 정의"), [round(v, 3) for v in rule_on])),
          "쓸모 판정이 정의에 따라 다른가": useful_by_def[0] != useful_by_def[1], "reference_only": ref, "model_use": model_use,
          "events": [[str(v) for v in e] for e in events],
          "conditions": {"deg": sc.DEG, "valve_pct": sc.VALVE, "hold_min": sc.HOLD, "per_week": sc.PER_WEEK, "event_c": sc.EVENT_C,
                         "merge_min": sc.MERGE, "ahead_min": sc.AHEAD, "same_min": sc.SAME_MIN, "edge_min": sc.EDGE, "on_max_pct": sc.ON_MAX,
                         "test_false_max": sc.TEST_FALSE_MAX, "rival_line_c": RIVAL, "ref_lines_c": sc.REF_LINES,
                         "out_of_range_max_pct": OUT_OF_RANGE_MAX, "model": settings},
          "blank_minutes": {c: int(test[c].isna().sum()) for c in ("water_supply_c", "water_sp_c", "valve_cmd_pct", "chiller_kw", "it_kw", "outdoor_c")},
          "outside_train_range_pct": rng,
          "sha256": {str(p.relative_to(ROOT)): sha(p) for p in [DATA / "test_locked_minute/facility.parquet", DATA / "test_locked_minute/cdz.parquet"]}
          | {line.split("  ")[1]: line.split("  ")[0] for line in now.splitlines()},
          "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
          "git_head": git("rev-parse", "HEAD"), "git_uncommitted": bool(git("status", "--short"))}
json.dump(record, open(OUT / "verdict.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
lines = [MODE, f"사건: {record['events'] or '없음'}", ""]
for k, v in main.items():
    lines.append(f"[{k}] {v['verdict']}" + (" (경계 근처)" if v.get("near_edge(4~6분)") else "") + f"\n  {v['sentence']}")
lines += [f"시험에서 직접 정한 규칙: 헛경보 {mine['시험 헛경보']}건, 켜진 시간 {rule_on[0]:.3f}%(처음 정의로는 {rule_on[1]:.3f}%)",
          f"'쓸모 있다'고 쓸 수 있나: {'예' if useful else '아니오'}" + ("" if useful_by_def[0] == useful_by_def[1] else f" (처음 정의로 재면 {'예' if useful_by_def[1] else '아니오'})"), f"모델: {model_use} {rng}", f"참고 상대: {ref}", "", table.to_string(index=False)]
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
