# 채점 함수가 README 규칙대로 세는지 확인한다. 직접 만든 가짜 값과 7/5 밤만 쓴다.
# 실행: python -X utf8 test_score.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as sc

T0 = pd.Timestamp("2021-01-01 00:00", tz="UTC")
ok = []


def t(m):
    return T0 + pd.Timedelta(minutes=m)


def on(n, *spans):
    s = pd.Series(False, index=pd.date_range(T0, periods=n, freq="1min"))
    for a, b in spans:          # a분부터 b분까지(양 끝 포함) 켜짐
        s.iloc[a:b + 1] = True
    return s


def water(n, *spans, hot=30.0):
    """사건 동안만 hot도, 나머지는 목표와 같은 18도."""
    return pd.DataFrame({"water_supply_c": on(n, *spans).map({True: hot, False: 18.0}), "water_sp_c": 18.0})


def check(name, got, want):
    assert got == want, f"{name}: {got} != {want}"
    ok.append(name)


check("9분만 이어지면 경보 없음", len(sc.find_alarms(on(300, (50, 58)))), 0)
check("10분이 다 지난 때가 경보 시각", sc.find_alarms(on(300, (50, 59)))["alarm"].tolist(), [t(60)])
a = sc.find_alarms(on(400, (50, 70), (121, 140)))        # 꺼진 분 71, 다음 경보 131 → 60분
check("꺼진 뒤 60분이면 같은 건", a["alarm"].tolist(), [t(60)])
a = sc.find_alarms(on(400, (50, 70), (122, 140)))        # 61분
check("꺼진 뒤 61분이면 다른 건", a["alarm"].tolist(), [t(60), t(132)])
check("첫 분부터 켜져 있으면 시작부터 켜짐", sc.find_alarms(on(400, (0, 30)))["at_start"].tolist(), [True])
check("채점 시작 전에 켜진 경보도 시작부터 켜짐", sc.find_alarms(on(400, (80, 130)), start=t(100))["at_start"].tolist(), [True])
check("시작 뒤에 10분이 차면 보통 경보", sc.find_alarms(on(400, (95, 130)), start=t(100))["at_start"].tolist(), [False])
check("시작 전에 끝난 경보는 안 센다", len(sc.find_alarms(on(400, (20, 60)), start=t(100))), 0)

check("27.0은 넘은 것이 아니다", sc.find_events(water(100, (10, 20), hot=27.0)), [])
check("60분 안에 다시 넘으면 같은 사건", sc.find_events(water(400, (100, 110), (171, 180))), [(t(100), t(181), t(181))])
check("61분이면 다른 사건", len(sc.find_events(water(400, (100, 110), (172, 180)))), 2)

w = water(1500, (800, 900))
for name, span, want, lead in [("6시간 전이면 진짜", (430, 445), "진짜", 360),
                               ("6시간 1분 전이면 헛경보", (429, 445), "헛경보", None),
                               ("사건 뒤에 켜지면 늦음", (795, 850), "늦음", -5),
                               ("사건이 끝난 뒤 켜지면 헛경보", (1000, 1020), "헛경보", None)]:
    r = sc.evaluate(on(1500, span), w)
    check(name, r["alarms"]["verdict"].tolist(), [want])
    if lead is not None:
        check(name + " (먼저 알린 시간)", r["leads"]["lead_min"].tolist(), [lead])
r = sc.evaluate(on(1500, (300, 850)), w)
x = r["leads"].iloc[0]
check("6시간보다 먼저 켜져 이어지면 '사건 전부터 켜져 있음', 켜진 때와 시간을 적는다",
      (x["note"], bool(np.isnan(x["lead_min"])), x["on_since"], x["on_hours_before"]), (sc.BEFORE, True, t(310), 8.17))
check("그 경보도 헛경보 건수에는 들어간다", (r["alarms"]["verdict"].tolist(), r["false"]), (["헛경보"], 1))
r = sc.evaluate(on(1500, (300, 500), (555, 850)), w)         # 꺼진 501에서 다시 켜진 565까지 64분 → 다른 건
check("끊겼다가 6시간 안에 새로 켜지면 새 경보로 잰다", (r["leads"]["note"][0], r["leads"]["lead_min"][0]), ("진짜", 235))
r = sc.evaluate(on(1500, (300, 500), (551, 850)), w)         # 60분 → 같은 건
check("60분 안에 다시 켜지면 사건 전부터 켜져 있던 것", r["leads"]["note"][0], sc.BEFORE)
r = sc.evaluate(on(1500, (700, 850)), w, start=t(720))
check("시작부터 켜진 경보는 1건으로 세고 시간에서 뺀다",
      (bool(np.isnan(r["leads"]["lead_min"][0])), r["leads"]["note"][0], r["n"]), (True, "시작부터 켜짐", 1))
r = sc.evaluate(on(1500, (380, 500), (720, 740)), w)["leads"].iloc[0], sc.evaluate(on(1500, (450, 500), (720, 740)), w)["leads"].iloc[0]
check("상대가 6시간보다 먼저 켜졌다 꺼지면 늦게 잡힌다(나에게 이길 수 있는 경우)", [x["lead_min"] for x in r], [70, 340])
r = sc.evaluate(on(1500, (500, 520), (700, 720)), w)
check("여럿이면 가장 먼저 켜진 것으로 잰다", r["leads"]["lead_min"].tolist(), [290])

f = pd.DataFrame({"water_supply_c": [20.3, 20.29, 20.3, 20.3, np.nan, 18.0], "water_sp_c": [18, 18, 18, np.nan, 18, 16.0],
                  "valve_cmd_pct": [95, 99, 94.9, 99, 99, 100]})
check("밸브·온도 경계, 빈 값은 꺼짐", sc.rule_signal(f, deg=2.3).tolist(), [True, False, False, False, False, False])
check("밸브를 안 보면 밸브 값과 상관없다", sc.rule_signal(f.assign(valve_cmd_pct=np.nan), valve=None).tolist(), [True, True, True, False, False, True])
check("목표가 16도면 18.0도에서 켜짐", sc.rule_signal(f).tolist()[-1], True)
check("고정선은 넘어야 켜짐", sc.line_signal(f, 20.29).tolist(), [True, False, True, True, False, False])
check("한도: 24일 3건, 20일 2건, 7일 1건", [sc.allowed(d) for d in (24, 20, 7)], [3, 2, 1])
V = sc.versus
check("견주기", [V(30, "진짜", 1, 20, "진짜", 1), V(25, "진짜", 1, 20, "진짜", 1), V(26, "진짜", 1, 20, "진짜", 1), V(24, "진짜", 0, 20, "진짜", 1),
                V(30, "진짜", 2, 20, "진짜", 1), V(np.nan, "놓침", 1, 20, "진짜", 1), V(np.nan, "놓침", 1, np.nan, "놓침", 1)],
      ["이김", "비슷함", "이김", "이김", "갈림", "짐", "비슷함"])
for note in (sc.BEFORE, sc.AT_START):
    check(f"판정 못 함: {note} (규칙 쪽, 상대 쪽 똑같이)", [V(np.nan, note, 1, 20, "진짜", 1), V(20, "진짜", 1, np.nan, note, 1)], [f"판정 못 함({note})"] * 2)
check("경계 근처는 4~6분", [sc.near_edge(d, 0) for d in (3, 4, 5, 6, 7, -5, np.nan)], [False, True, True, True, False, True, False])
U = sc.useful
bad = "이 한 사건에서 10분 먼저 알렸지만, 시험 구간에서 헛경보가 "
check("이겼어도 시험 헛경보 2건 이상이거나 켜진 시간이 1%를 넘으면 쓸모 있다고 말할 수 없다",
      [sc.sentence("이김", {"lead_min": 30, "note": "진짜"}, {"lead_min": 20, "note": "진짜"}, 18.5, n, p) for n, p in ((2, 0.3), (0, 1.2), (1, 1.0))],
      [bad + "2건(켜진 시간 0.3%)이라 쓸모 있다고 말할 수 없다.", bad + "0건(켜진 시간 1.2%)이라 쓸모 있다고 말할 수 없다.",
       "이 한 사건에서 직접 정한 규칙은 연습 구간에서 헛경보 수가 같은 가장 낮은 고정선(18.5℃)보다 10분 먼저 알렸다."])
check("쓸모 있다의 네 조건", [U("이김", "비슷함", 1, 1.0), U("비슷함", "비슷함", 0, 0), U("이김", "짐", 0, 0), U("이김", "비슷함", 2, 0), U("이김", "비슷함", 0, 1.01),
                             U("이김", "판정 못 함(x)", 0, 0)], [True, False, False, False, False, False])
o = on(1500, (100, 199), (700, 850))
g = w.copy()                                                  # 사건 800~900, 901에 바로 18도 → 440~900분을 뺀다
keep = sc.outside(g.index, sc.find_events(g))
check("켜진 시간에서 사건 앞 6시간~사건 끝을 뺀다", (int((~keep).sum()), round(sc.on_pct(o, keep), 3)), (461, round(100 / 1039 * 100, 3)))
g.iloc[901:1000, 0] = 20.0                                    # 99분 동안 목표+2도에 머물다 1000에 돌아온다
check("식는 동안도 뺀다(목표+2도 아래로 돌아올 때까지)", sc.cooled(g, t(901)), t(1000))
check("처음 정의(27도 이하로 내려온 때)로도 잴 수 있다",
      [int((~sc.outside(g.index, sc.find_events(g), first_def=x)).sum()) for x in (False, True)], [560, 461])
r = [sc.evaluate(on(1500, s), g)["alarms"]["verdict"].tolist() for s in ((850, 870), (930, 960), (990, 999), (991, 1010))]
check("사건이 끝날 때(1000분)까지 켜지면 늦음, 그 뒤에 켜지면 헛경보", r, [["늦음"], ["늦음"], ["늦음"], ["헛경보"]])
g.iloc[901:, 0] = 25.0
check("안 돌아오면 6시간까지만 뺀다", sc.cooled(g, t(901)), t(1261))
check("안 돌아오면 6시간까지는 늦음, 그 뒤는 헛경보",
      [sc.evaluate(on(1500, s), g)["alarms"]["verdict"].tolist() for s in ((1251, 1270), (1252, 1270))], [["늦음"], ["헛경보"]])
check("알림이 켜져 있던 분은 10분을 뺀 만큼", int(sc.held(on(300, (50, 79), (100, 105))).sum()), 20)


def L(lead, note="진짜", hours=np.nan):
    return {"lead_min": lead, "note": note, "on_hours_before": hours}


S = sc.sentence
check("미리 정한 문장이 그대로 나온다",
      [S("이김", L(30), L(20), 18.5), S("짐", L(10), L(20), 18.5), S("짐", L(10), L(20)), S(f"판정 못 함({sc.BEFORE})", L(np.nan, sc.BEFORE, 9.5), L(20), 18.5)],
      ["이 한 사건에서 직접 정한 규칙은 연습 구간에서 헛경보 수가 같은 가장 낮은 고정선(18.5℃)보다 10분 먼저 알렸다.",
       "고정선 18.5℃가 10분 먼저 알렸다. 직접 정한 규칙은 이 사건에서 낫지 않았다.",
       "밸브를 안 본 같은 규칙이 10분 먼저 알렸다. 밸브 조건은 이 사건에서 알림을 늦췄다.",
       "사건 9.5시간 전부터 켜져 있어 예고가 아니라 상시 경보였다. 견줄 수 없었다. (직접 정한 규칙 9.5시간 전)"])
check("비슷함 문장은 상대에 따라 다르다", [S("비슷함", L(20), L(20), 18.5)[:5], S("비슷함", L(20), L(20))[:3]], ["물이 한 ", "밸브를"])
check("상대만 놓침", [S("이김", L(30), L(np.nan, "놓침"), 18.5), S("이김", L(-5, "늦음"), L(np.nan, "놓침"), 18.5)],
      ["상대는 이 사건을 알리지 못했고 직접 정한 규칙은 30분 먼저 알렸다.", sc.NO_SENTENCE])
check("나에게 이김", S("이김", L(300), L(60)), "밸브를 안 본 규칙보다 240분 먼저 알렸다(나는 먼저 켜졌다 꺼졌다).")
check("시작부터 켜짐은 판정 못 함과 같은 문장", S(f"판정 못 함({sc.AT_START})", L(np.nan, sc.AT_START, 3.0), L(20), 18.5),
      "사건 3.0시간 전부터 켜져 있어 예고가 아니라 상시 경보였다. 견줄 수 없었다. (직접 정한 규칙 3.0시간 전)")
check("더 낮은 고정선으로도 같은 결과", [bool(sc.lower_line_tail(*x)) for x in
      (("비슷함", "이김", "이김"), ("짐", "비슷함", "이김"), ("이김", "이김", "이김"), ("비슷함", "비슷함", "비슷함"), ("판정 못 함(x)", "이김", "이김"))],
      [True, True, False, False, False])
check("둘 다 놓침, 직접 정한 규칙만 놓침", [S("비슷함", L(np.nan, "놓침"), L(np.nan, "놓침"), 18.5), S("비슷함", L(np.nan, "놓침"), L(np.nan, "놓침")),
                                     S("짐", L(np.nan, "놓침"), L(20), 18.5), S("짐", L(np.nan, "놓침"), L(20))],
      ["두 신호 모두 이 사건을 미리 알리지 못했다."] * 2 + ["고정선 18.5℃는 20분 먼저 알렸지만 직접 정한 규칙은 이 사건을 미리 알리지 못했다.",
       "밸브를 안 본 같은 규칙은 20분 먼저 알렸지만 직접 정한 규칙은 이 사건을 미리 알리지 못했다."])
check("표에 없는 결과는 문장을 만들지 않는다", [S("갈림", L(30), L(20), 18.5), S("짐", L(np.nan, "놓침"), L(-5, "늦음"), 18.5)], [sc.NO_SENTENCE] * 2)

# 7/5 밤: 시간표(+1도 00:09, +2도 00:13, +3도 00:17)와 맞는지
f = pd.read_parquet(HERE / "data/dev_minute/facility.parquet").loc["2021-07-05 12:00":"2021-07-06 12:00"]
for deg, hhmm in ((1, "00:09"), (2, "00:13"), (3, "00:17")):
    s = sc.rule_signal(f, valve=0, deg=deg)
    check(f"7/5 +{deg}도 시작", s.index[s][0].strftime("%H:%M"), hhmm)
r = sc.evaluate(sc.rule_signal(f), f)
check("7/5 직접 정한 규칙은 00:23에 1건, 따로 적는 헛경보",
      (r["alarms"]["alarm"].dt.strftime("%H:%M").tolist(), r["false"], r["false_seen_0705"]), (["00:23"], 1, 1))
print(f"{len(ok)}개 모두 통과")
print("\n".join(" - " + x for x in ok))
