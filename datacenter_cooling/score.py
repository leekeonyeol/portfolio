# =====================================================================
#  경보 세기와 채점 (연습 구간과 시험 구간이 같은 함수를 쓴다)
# =====================================================================
# 규칙: README "채점 규칙". 여기 값은 시험 구간을 열기 전에 정했다.
# 이 파일은 데이터를 읽지 않는다. 함수와 정한 값만 있다.
import numpy as np
import pandas as pd

DEG = 2.0          # 직접 정한 기준: 목표보다 2도 이상
HOLD = 10          # 직접 정한 기준: 10분 이어지면 알림
PER_WEEK = 1       # 직접 정한 기준: 헛경보는 일주일에 1번까지
VALVE = 95.0       # 연습 구간 분포를 보고 정한 값: 밸브를 다 열었다 = 명령 95% 이상
REF_LINES = (18.0, 20.0, 22.0, 24.0)   # 참고로만 적는 고정선. 본 판정 상대(가)는 compare_dev.py가 연습 구간에서 고른다
EVENT_C = 27.0     # 채점 규칙: 맞힐 사건 = 1분 평균이 27.0도를 넘음
MERGE = 60         # 채점 규칙: 60분 안에 다시 켜지면 같은 건
AHEAD = 360        # 채점 규칙: 경보 뒤 6시간 안에 사건이 오면 진짜
SAME_MIN = 5       # 5분 이하 차이면 같은 시간으로 본다 (채점 규칙)
EDGE = (4, 6)      # 채점 규칙: 차이가 4~6분이면 "경계 근처"라고 적는다
ON_MAX = 1.0       # 채점 규칙: 켜진 시간은 1% 이하
TEST_FALSE_MAX = 1 # 채점 규칙: 시험 헛경보가 2건 이상이면 "쓸모 있다"고 쓰지 않는다
BEFORE, AT_START = "사건 전부터 켜져 있음", "시작부터 켜짐"
SEEN = (pd.Timestamp("2021-07-05 23:57", tz="UTC"), pd.Timestamp("2021-07-06 01:00", tz="UTC"))
MIN = pd.Timedelta("1min")


# ---- 신호: 1분마다 참/거짓. 빈 값이 있으면 거짓 ----
def rule_signal(f, valve=VALVE, deg=DEG):
    """직접 정한 규칙: 밸브를 다 열었는데도 물이 목표보다 deg도 이상 덥다. valve=None이면 밸브를 안 본다(상대 나)."""
    over = (f["water_supply_c"] - f["water_sp_c"]).round(3)   # 20.3-18이 2.3000…07이 되는 것을 막는다
    return (over >= deg) if valve is None else (f["valve_cmd_pct"] >= valve) & (over >= deg)


def line_signal(f, line):
    return f["water_supply_c"].round(3) > line


def _runs(on):
    """참이 이어진 구간들의 (첫 위치, 꺼진 위치). 꺼진 위치는 처음 거짓이 된 분."""
    d = np.diff(np.concatenate([[0], np.asarray(on, dtype=bool).astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merge(spans):
    """꺼진 분부터 다음에 켜질 때까지 MERGE분 이하면 같은 건으로 묶는다."""
    out = []
    for s, off in spans:
        if out and s - out[-1][1] <= MERGE:
            out[-1][1] = off
        else:
            out.append([s, off])
    return out


def cooled(f, off):
    """'사건이 끝날 때': 27도 이하로 내려온 뒤 물이 목표+2도 아래로 처음 돌아온 분. 늦어도 6시간 뒤."""
    last = off + AHEAD * MIN
    over = (f["water_supply_c"] - f["water_sp_c"]).round(3)[off:last]
    back = over.index[over < DEG]
    return back[0] if len(back) else last


def find_events(f):
    """맞힐 사건: (27도를 처음 넘은 분, 27도 이하로 내려온 분, 사건이 끝날 때)."""
    t0 = f.index[0]
    spans = [(t0 + s * MIN, t0 + off * MIN) for s, off in _merge(_runs(f["water_supply_c"].round(3) > EVENT_C))]
    return [(s, off, cooled(f, off)) for s, off in spans]


def find_alarms(on, hold=HOLD, start=None):
    """경보 목록. on은 빠진 분 없이 1분 간격이어야 한다. start 앞은 이어짐을 보는 데만 쓴다.
    알린 때 = 조건이 맞기 시작한 분 + hold분."""
    t0 = on.index[0]
    assert on.index.equals(pd.date_range(t0, periods=len(on), freq="1min")), "1분 간격이 아니다"
    start = t0 if start is None else start
    spans = _merge([(s + hold, off) for s, off in _runs(on) if off - s >= hold])
    rows = []
    for s, off in spans:
        alarm, end = t0 + int(s) * MIN, t0 + int(off) * MIN
        if end < start or (end == start and alarm < start):
            continue
        # 채점 시작 때 이미 켜져 있었거나, 자료 첫 분부터 조건이 맞았던 경보
        rows.append({"alarm": alarm, "off": end, "at_start": bool(alarm <= start or s == hold)})
    return pd.DataFrame(rows, columns=["alarm", "off", "at_start"])


def judge(alarms, events):
    """경보마다 진짜 / 헛경보 / 늦음. 사건이 시작된 뒤 '사건이 끝날 때'까지 켜지면 늦음, 그 뒤에 켜지면 헛경보."""
    a = alarms.copy()
    verdict, target = [], []
    for x in a["alarm"]:
        v, tg = "헛경보", pd.NaT
        for s, off, end in events:
            if s < x <= end:
                v, tg = "늦음", s
                break
            if pd.Timedelta(0) <= s - x <= AHEAD * MIN:
                v, tg = "진짜", s
                break
        verdict.append(v)
        target.append(tg)
    a["verdict"] = verdict
    a["event"] = pd.to_datetime(pd.Series(target, index=a.index, dtype=object), utc=True)
    a["seen_0705"] = [v == "헛경보" and x <= SEEN[1] and o >= SEEN[0]
                      for v, x, o in zip(a["verdict"], a["alarm"], a["off"])]
    return a


def leads(judged, events):
    """사건마다 몇 분 먼저 알렸나. 음수면 늦음. 빈칸이면 놓쳤거나, 6시간보다 먼저 켜져 이어졌거나, 시작부터 켜짐."""
    rows = []
    for s, off, end in events:
        m = judged[judged["event"] == s].sort_values("alarm")
        on = judged[(judged["alarm"] <= s) & (judged["off"] > s)]
        row = {"event": s, "event_off": off, "lead_min": np.nan, "note": "놓침", "on_at_event": len(on) > 0,
               "on_since": on["alarm"].iloc[0] if len(on) else pd.NaT,
               "on_hours_before": round((s - on["alarm"].iloc[0]) / pd.Timedelta("1h"), 2) if len(on) else np.nan}
        if len(m):
            x = m.iloc[0]
            row["note"] = AT_START if x["at_start"] else x["verdict"]
            if x["at_start"]:
                row["on_since"], row["on_hours_before"] = x["alarm"], round((s - x["alarm"]) / pd.Timedelta("1h"), 2)
            else:
                row["lead_min"] = (s - x["alarm"]) / MIN
        elif len(on):
            row["note"] = BEFORE
        rows.append(row)
    return pd.DataFrame(rows, columns=["event", "event_off", "lead_min", "note", "on_at_event", "on_since", "on_hours_before"])


def outside(index, events, first_def=False):
    """맞힐 사건 앞 6시간부터 '사건이 끝날 때'까지를 뺀 나머지 분. first_def면 처음 정의(27도 이하로 내려온 때)로 끝을 잡는다."""
    keep = pd.Series(True, index=index)
    for s, off, end in events:
        keep[(index >= s - AHEAD * MIN) & (index < (off if first_def else end))] = False
    return keep


def on_pct(on, keep=None):
    """켜진 시간(%) = 조건이 맞은 분 / 전체 분."""
    on = on if keep is None else on[keep]
    return float(on.mean() * 100) if len(on) else np.nan


def held(on, hold=HOLD):
    """알림이 켜져 있던 분(10분이 다 찬 뒤부터 조건이 거짓이 되기 전까지)."""
    out = np.zeros(len(on), dtype=bool)
    for s, off in _runs(on):
        out[s + hold:max(off, s + hold)] = True
    return pd.Series(out, index=on.index)


def allowed(days):
    """이 기간에 봐줄 수 있는 헛경보 건수."""
    return int(np.floor(days / 7 * PER_WEEK))


def evaluate(on, f, hold=HOLD, start=None):
    """f에는 water_supply_c와 water_sp_c가 있어야 한다."""
    start = on.index[0] if start is None else start
    ev = [x for x in find_events(f) if x[1] > start]
    a = judge(find_alarms(on, hold, start), ev)
    days = (on.index[-1] + MIN - start) / pd.Timedelta("1D")
    false = int((a["verdict"] == "헛경보").sum())
    return {"alarms": a, "events": ev, "leads": leads(a, ev), "days": days, "n": len(a), "false": false,
            "false_seen_0705": int(a["seen_0705"].sum()), "allowed": allowed(days), "in_limit": false <= allowed(days)}


def versus(lead_a, note_a, false_a, lead_b, note_b, false_b):
    """a가 b를 이겼나. 시간은 시험 구간 첫 사건, 헛경보는 연습 구간 건수."""
    for note in (BEFORE, AT_START):
        if note in (note_a, note_b):
            return f"판정 못 함({note})"
    la, lb = (-np.inf if pd.isna(x) else x for x in (lead_a, lead_b))
    d = 0 if la == lb else la - lb
    time = 0 if abs(d) <= SAME_MIN else np.sign(d)
    fewer = np.sign(false_b - false_a)
    if time == 0 and fewer == 0:
        return "비슷함"
    if time >= 0 and fewer >= 0:
        return "이김"
    if time <= 0 and fewer <= 0:
        return "짐"
    return "갈림"


def near_edge(lead_a, lead_b):
    """시간 차이가 4~6분이면 참."""
    return bool(EDGE[0] <= abs(lead_a - lead_b) <= EDGE[1])      # 빈칸이면 거짓


def quiet(test_false, test_on_pct):
    """시험에서 헛경보가 1건 이하이고 켜진 시간이 1% 이하인가. test_on_pct는 '사건이 끝날 때'까지 뺀 값이다."""
    return bool(test_false <= TEST_FALSE_MAX and test_on_pct <= ON_MAX)


def useful(vs_a, vs_b, test_false, test_on_pct):
    """README의 네 조건을 다 채울 때만 "쓸모 있다"고 쓸 수 있다."""
    return bool(vs_a == "이김" and vs_b in ("이김", "비슷함") and quiet(test_false, test_on_pct))


NO_SENTENCE = "미리 정한 문장 없음(새로 짓지 않는다)"


def sentence(verdict, rule, rival, line=None, test_false=0, test_on_pct=0.0):
    """미리 정한 문장. rule·rival은 leads()의 첫 줄. line이 있으면 상대 가(고정선), 없으면 상대 나(밸브 안 봄)."""
    d = rule["lead_min"] - rival["lead_min"]
    if BEFORE in verdict or AT_START in verdict:
        who = [(n, r) for n, r in (("직접 정한 규칙", rule), ("상대", rival)) if r["note"] in (BEFORE, AT_START)]
        when = ", ".join(f"{n} {r['on_hours_before']:.1f}시간 전" for n, r in who)
        return f"사건 {max(r['on_hours_before'] for _, r in who):.1f}시간 전부터 켜져 있어 예고가 아니라 상시 경보였다. 견줄 수 없었다. ({when})"
    if rule["note"] == "놓침" and rival["note"] == "놓침":
        return "두 신호 모두 이 사건을 미리 알리지 못했다."
    if rule["note"] == "놓침" and rival["lead_min"] > 0:
        return (f"{f'고정선 {line}℃는' if line else '밸브를 안 본 같은 규칙은'} {rival['lead_min']:.0f}분 먼저 알렸지만 "
                "직접 정한 규칙은 이 사건을 미리 알리지 못했다.")
    if verdict == "비슷함" and pd.notna(d):
        return ("물이 한 방향으로 데워진 이 사건에서는 온도선의 높이가 알림 시각을 정했다. 밸브와 목표 온도를 보는 조건은 보탠 것이 없었다."
                if line else "밸브를 보는 조건은 알림 시각과 헛경보 수를 바꾸지 않았다.")
    if verdict == "이김":
        only = rival["note"] == "놓침" and rule["lead_min"] > 0        # 상대만 놓침
        if not only and not d > SAME_MIN:
            return NO_SENTENCE
        early = rule["lead_min"] if only else d
        if not quiet(test_false, test_on_pct):
            return (f"이 한 사건에서 {early:.0f}분 먼저 알렸지만, 시험 구간에서 헛경보가 {test_false}건(켜진 시간 {test_on_pct:.1f}%)이라 "
                    "쓸모 있다고 말할 수 없다.")
        if only:
            return f"상대는 이 사건을 알리지 못했고 직접 정한 규칙은 {early:.0f}분 먼저 알렸다."
        return (f"이 한 사건에서 직접 정한 규칙은 연습 구간에서 헛경보 수가 같은 가장 낮은 고정선({line}℃)보다 {early:.0f}분 먼저 알렸다." if line
                else f"밸브를 안 본 규칙보다 {early:.0f}분 먼저 알렸다(나는 먼저 켜졌다 꺼졌다).")
    if verdict == "짐" and -d > SAME_MIN:
        return (f"고정선 {line}℃가 {-d:.0f}분 먼저 알렸다. 직접 정한 규칙은 이 사건에서 낫지 않았다." if line
                else f"밸브를 안 본 같은 규칙이 {-d:.0f}분 먼저 알렸다. 밸브 조건은 이 사건에서 알림을 늦췄다.")
    return NO_SENTENCE


def lower_line_tail(vs_a, vs_20, vs_22):
    """20·22도에는 이겼는데 더 낮은 상대 가에는 비슷하거나 졌으면 붙이는 말."""
    return "더 낮은 고정선으로도 같은 결과였다." if "이김" in (vs_20, vs_22) and vs_a in ("비슷함", "짐") else ""


NO_EVENT = "27℃를 넘은 때가 없어 채점하지 않았다."
