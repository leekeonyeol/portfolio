# =====================================================================
#  CALCE CS2 사이클 특징: 전처리 csv -> 사이클 1개 = 1행 csv (배터리마다 같은 함수)
# =====================================================================
# 입력: <입력 폴더>\CS2_<번호>_clean.csv (읽기만 함)
# 출력: CS2_<번호>_features.csv, CS2_all_features.csv, excluded_cycles.csv (--out, 기본값은 이 스크립트 폴더)
# 특징 12개의 정의·반올림과 제외 규칙 P1~P4는 35번에서 먼저 정한 것을 네 배터리에 그대로 쓴다.
# 배터리 번호는 파일 이름과 battery 열에만 쓴다. 번호에 따라 달라지는 계산은 없다.
# 실행: python -X utf8 make_features.py <CS2_번호_clean.csv가 있는 폴더> 35 36 37 38
import argparse
import gc
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
QD_MIN = 0.05      # P1: 방전 없이 끝난 사이클
V_CUTOFF = 2.7     # P3: 방전 하한 전압(프로토콜), 기록 분해능 여유 0.01 V
V_TOL = 0.01
Q_NOM = 1.1        # 정격 용량(Ah), SOH 보고용
COLS = ["cycle", "Qd", "Qc", "CE", "Vmean", "R", "CC", "CV", "Tdis", "dT3941", "Vrest", "Rdc", "relax"]
DEC = {"Qd": 5, "Qc": 5, "CE": 4, "Vmean": 4, "R": 5, "CC": 2, "CV": 2, "Tdis": 2,
       "dT3941": 2, "Rdc": 5, "relax": 4}   # 반올림 자릿수 (Vrest는 원본 값 그대로)
RAW = {"source_file": "file", "Cycle_Index": "ci", "Step_Index": "st", "Data_Point": "dp", "Test_Time(s)": "t",
       "Step_Time(s)": "stt", "Current(A)": "I", "Voltage(V)": "V", "Charge_Capacity(Ah)": "qc",
       "Discharge_Capacity(Ah)": "qd", "Internal_Resistance(Ohm)": "Rint", "Date_Time": "date"}
WHY = {"P1": "P1 방전 없음(Qd<0.05Ah)",
       "P2": "P2 CV 충전 건너뜀(CV=0분)",
       "P3e": "P3 경계 잘림(끝): 방전이 2.7V 전에 기록 끝",
       "P3s": "P3 경계 잘림(시작): 앞 사이클이 완전 방전 전에 끝나 충전이 방전 상태에서 시작 안 함"}
KEY = ["file", "ci"]
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 300)


def title(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


# #####################################################################
#  1. 읽기 + 입력이 계산 전제에 맞는지 확인
# #####################################################################
def load(path):
    df = pd.read_csv(path, usecols=list(RAW), encoding="utf-8-sig", float_precision="round_trip").rename(columns=RAW)
    df["file"] = df.file.str.replace(r"\.xlsx$", "", regex=True)
    num = ["ci", "st", "dp", "t", "stt", "I", "V", "qc", "qd", "Rint"]
    bad = [c for c in num if not pd.api.types.is_numeric_dtype(df[c])]
    print("파일", df.file.nunique(), "/ 행", len(df), "/ 기준 날짜(Date_Time)", df.date.min(), "~", df.date.max())
    print("숫자형 아닌 컬럼:", bad, "/ 결측 칸:", int(df.isna().sum().sum()))
    # 행 순서 = 파일 안 기록 순서인가 (스텝 구간·첫 행·마지막 행을 쓰는 계산의 전제)
    g = df.groupby("file", sort=False)
    assert not bad and int(df.isna().sum().sum()) == 0
    assert int(df.file.ne(df.file.shift()).sum()) == df.file.nunique(), "한 파일의 행이 여러 곳에 흩어져 있음"
    assert (g.dp.diff().dropna() == 1).all(), "Data_Point 가 1씩 늘지 않음(행 빠짐·겹침·순서 바뀜)"
    assert (g.t.diff().dropna() > 0).all(), "Test_Time 이 늘지 않음"
    assert (g.ci.diff().dropna() >= 0).all(), "파일 안에서 Cycle_Index 가 줄어듦"
    print("행 순서 확인: 파일이 이어져 있음 / Data_Point 1씩 증가 / Test_Time 증가 / Cycle_Index 줄지 않음")
    print("파일 첫 행 누적 용량(충전·방전) 최대:", g.qc.first().max(), g.qd.first().max())
    return df


# #####################################################################
#  2. 사이클 특징 12개
# #####################################################################
def extra(x):
    I, V, t = x.I.values, x.V.values, x.t.values
    cc = (I > 0.5) & (I < 0.6)
    i39, i41 = np.flatnonzero(cc & (V >= 3.9)), np.flatnonzero(cc & (V >= 4.1))
    dT = (t[i41[0]] - t[i39[0]]) / 60 if len(i39) and len(i41) else np.nan
    prevI = np.r_[np.nan, I[:-1]]
    s = np.flatnonzero((I < -1.0) & (np.abs(prevI) < 0.01))
    Vpre = V[s[0] - 1] if len(s) else np.nan
    Rdc = (Vpre - V[s[0]]) / -I[s[0]] if len(s) else np.nan
    d = np.flatnonzero(I < -1.0)
    relax = np.nan
    if len(d):
        r = np.flatnonzero((np.arange(len(I)) > d[0]) & (I >= -1.0) & (np.abs(I) < 0.01))
        if len(r):
            relax = V[r[-1]] - V[d[-1]]
    # late39: CC 충전 첫 기록부터 이미 3.9V 이상인가 (보고용, csv에는 안 넣음)
    late = bool(len(i39) and i39[0] == np.flatnonzero(cc)[0])
    return pd.Series({"dT3941": dT, "Vrest": Vpre, "Rdc": Rdc, "relax": relax, "late39": late})


def cycle_features(df):
    g = df.groupby(KEY, sort=False)
    # --- 스텝 구간: 같은 사이클 안에서 Step_Index 가 바뀌는 곳마다 새 구간
    df["blk"] = (df.st.ne(df.st.shift()) | df.ci.ne(df.ci.shift()) | df.file.ne(df.file.shift())).cumsum()
    b = df.groupby("blk").agg(file=("file", "first"), ci=("ci", "first"), st=("st", "first"),
                              Imin=("I", "min"), Imax=("I", "max"), dur=("stt", "last"), V1=("V", "last"))
    span = b.Imax - b.Imin
    b["kind"] = np.select([(b.Imin > 0.3) & (span < 0.05),
                           (b.Imax > 0.01) & (b.Imin >= -0.001) & (span >= 0.05),
                           b.Imax < -0.01], ["cc", "cv", "dis"], "other")
    tm = b.pivot_table(index=KEY, columns="kind", values="dur", aggfunc="sum", fill_value=0.0)

    c = g.agg(date=("date", "first"), qcCum=("qc", "max"), qdCum=("qd", "max")).reset_index()
    c["qcCum"] = c.qcCum.clip(lower=0).round(5)
    c["qdCum"] = c.qdCum.clip(lower=0).round(5)
    c = c.merge(tm, left_on=KEY, right_index=True, how="left")
    for k in ["cc", "cv", "dis"]:
        c[k] = (c[k].fillna(0.0) / 60).round(2)

    dis = df[df.I < -0.01]
    c = c.merge(dis.groupby(KEY).V.mean().round(4).rename("Vmean"), left_on=KEY, right_index=True, how="left")
    rmed = dis[dis.Rint > 0].groupby(KEY).Rint.apply(lambda s: np.sort(s.values)[len(s) // 2])
    c = c.merge(rmed.round(5).rename("R"), left_on=KEY, right_index=True, how="left")

    # --- 누적 용량 -> 사이클별 (파일 안 Cycle_Index 순 차이)
    c = c.sort_values(KEY).reset_index(drop=True)
    c["Qc"] = (c.qcCum - c.groupby("file").qcCum.shift().fillna(0)).round(5)
    c["Qd"] = (c.qdCum - c.groupby("file").qdCum.shift().fillna(0)).round(5)
    c["CE"] = (c.Qd / c.Qc.where(c.Qc > 0)).round(4)

    c = c.merge(g[["I", "V", "t"]].apply(extra), left_on=KEY, right_index=True, how="left")
    c["late39"] = c.late39.astype(bool)
    for k in ["dT3941", "Vrest", "Rdc", "relax"]:
        c[k] = c[k].astype(float)
    c = c.rename(columns={"cc": "CC", "cv": "CV", "dis": "Tdis"})
    for k, n in DEC.items():
        c[k] = c[k].round(n)

    # --- P3 판단용: 방전 스텝이 2.7 V 컷오프까지 갔는가
    dend = b[b.kind == "dis"].groupby(KEY).V1.last().rename("Vdis_end")
    c = c.merge(dend, left_on=KEY, right_index=True, how="left")
    c = c.sort_values("date", kind="stable").reset_index(drop=True)   # 시작 시각순
    c["end_cut"] = ~(c.Vdis_end <= V_CUTOFF + V_TOL)                  # 방전 없음(NaN)도 True
    c["start_cut"] = c.end_cut.shift(fill_value=False)                # 바로 앞 사이클이 끝 잘림
    seq = b.groupby(KEY).st.apply(lambda s: "-".join(map(str, s))).rename("steps")
    return c.merge(seq, left_on=KEY, right_index=True, how="left")


# #####################################################################
#  3. 제외 규칙 P1 -> P2 -> P3 (P4: 걸리면 행 전체를 뺀다)
# #####################################################################
def mark_excluded(c):
    c["reason"] = ""
    count = {}
    for k, mask in [("P1", c.Qd < QD_MIN), ("P2", c.CV == 0), ("P3e", c.end_cut), ("P3s", c.start_cut)]:
        sel = mask & (c.reason == "")
        c.loc[sel, "reason"] = WHY[k]
        count[k] = int(sel.sum())
    also = (c.end_cut | c.start_cut) & ~c.reason.str.startswith("P3")
    c.loc[also, "reason"] += " / P3 경계 잘림에도 해당"
    return count


# #####################################################################
#  4. 보고용 점검 (아무것도 지우지 않음)
# #####################################################################
def report(c, fin, count):
    n = len(c)
    print("스텝 순서별 사이클 수:", c.steps.value_counts().to_dict())
    print(f"원본 사이클 {n} -> P1 -{count['P1']} = {n - count['P1']} -> P2 -{count['P2']} = {n - count['P1'] - count['P2']}"
          f" -> P3 -{count['P3e'] + count['P3s']}(끝 {count['P3e']}, 시작 {count['P3s']}) = {len(fin)}")
    print("P3 에 걸린 사이클 전체(다른 이유로 이미 빠진 것 포함):")
    print(c[c.end_cut | c.start_cut][["file", "ci", "date", "steps", "Vdis_end", "Qc", "Qd", "CE", "CC", "CV", "reason"]].to_string())

    x = fin[COLS[1:]]
    print("\n열별 범위와 빈칸:")
    print(pd.DataFrame({"min": x.min(), "median": x.median(), "max": x.max(), "빈칸": x.isna().sum(), "0값": (x == 0).sum()}).to_string())

    soh = fin.Qd / Q_NOM * 100
    low = fin.cycle[soh < 80]
    print(f"\nSOH(Qd/{Q_NOM}): 첫 {soh.iloc[0]:.1f}% / 끝 {soh.iloc[-1]:.1f}% / 80% 아래 첫 사이클 {low.iloc[0]}"
          f" / 80% 이상인 마지막 사이클 {fin.cycle[soh >= 80].iloc[-1]}")

    prev = c.reason.shift(fill_value="")[c.reason == ""].values        # 최종 행의 시간순 바로 앞 사이클이 빠진 이유
    after_p2 = pd.Series(prev, index=fin.index).str.startswith("P2")
    first = fin.file_cycle == 1
    odd = (fin.CE < 0.95) | (fin.CE > 1.05)
    print(f"CE 0.95~1.05 밖 {int(odd.sum())}개 (그중 P2로 뺀 사이클 바로 다음 {int((odd & after_p2).sum())}, 파일 첫 사이클 {int((odd & first).sum())})"
          f" / P2로 뺀 사이클 바로 다음인 최종 행 {int(after_p2.sum())}개")
    if odd.any():
        print(fin[odd].assign(P2다음=after_p2[odd])[["cycle", "file", "file_cycle", "P2다음", "Qc", "Qd", "CE", "CC", "CV"]].to_string(index=False))
    jump = (fin.Qd - fin.Qd.rolling(11, center=True, min_periods=6).median()).abs()
    print(f"Qd 가 앞뒤 11사이클 중앙값에서 0.05Ah 넘게 벗어난 행 {int((jump > 0.05).sum())}개:", fin.cycle[jump > 0.05].tolist())
    late = fin.late39
    print(f"dT3941: CC 첫 기록부터 이미 3.9V 이상인 행(이때는 충전 시작~4.1V 시간이 됨) {int(late.sum())}개",
          f"(cycle {fin.cycle[late].min()}~{fin.cycle[late].max()}, 이 중 SOH 최대 {soh[late].max():.1f}%)" if late.any() else "")


def run(battery, in_dir):
    title(f"CS2_{battery}")
    df = load(os.path.join(in_dir, f"CS2_{battery}_clean.csv"))
    c = cycle_features(df)
    count = mark_excluded(c)
    fin = c[c.reason == ""].reset_index(drop=True).rename(columns={"ci": "file_cycle"})
    fin.insert(0, "cycle", np.arange(1, len(fin) + 1))
    exc = c[c.reason != ""].rename(columns={"ci": "file_cycle"})[["file", "file_cycle", "reason"]]
    report(c, fin, count)
    out = fin[COLS + ["file", "file_cycle"]]
    assert out.duplicated(["file", "file_cycle"]).sum() == 0
    assert not set(zip(exc.file, exc.file_cycle)) & set(zip(out.file, out.file_cycle))
    assert len(out) + len(exc) == len(c) == df.groupby(KEY).ngroups
    print("assert 통과: (file, file_cycle) 중복 0 / 최종 %d + 제외 %d = 원본 %d" % (len(out), len(exc), len(c)))
    return out, exc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir", help="CS2_<번호>_clean.csv 가 있는 폴더")
    ap.add_argument("batteries", nargs="+", help="배터리 번호 목록 (예: 35 36 37 38)")
    ap.add_argument("--out", default=HERE, help="출력 폴더")
    a = ap.parse_args()
    paths = {b: os.path.join(a.out, f"CS2_{b}_features.csv") for b in a.batteries}
    p_all, p_exc = os.path.join(a.out, "CS2_all_features.csv"), os.path.join(a.out, "excluded_cycles.csv")
    for p in [*paths.values(), p_all, p_exc]:
        assert not os.path.exists(p), f"이미 있음(덮어쓰지 않음): {p}"

    outs, excs = [], []
    for b in a.batteries:          # 하나씩 읽고 비운다 (메모리)
        out, exc = run(b, a.in_dir)
        gc.collect()
        out.to_csv(paths[b], index=False, encoding="utf-8")
        print("저장:", paths[b], len(out), "행")
        out.insert(0, "battery", b)
        exc.insert(0, "battery", b)
        outs.append(out)
        excs.append(exc)

    title("합치기")
    for p, parts in [(p_all, outs), (p_exc, excs)]:
        d = pd.concat(parts, ignore_index=True)
        d.to_csv(p, index=False, encoding="utf-8")
        print("저장:", p, len(d), "행", d.battery.value_counts(sort=False).to_dict())
