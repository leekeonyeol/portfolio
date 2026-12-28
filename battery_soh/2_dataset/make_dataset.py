# =====================================================================
#  CALCE CS2 학습용 표: 사이클 특징 csv + 정답(몇 사이클 뒤 SOH) (배터리마다 같은 함수)
# =====================================================================
# 입력: <입력 폴더>\CS2_<번호>_features.csv (읽기만 함)
# 출력: CS2_<번호>_dataset.csv (--out, 기본값은 이 스크립트 폴더)
# 열: cycle, file, file_cycle, 특징 12개, SOH(지금), SOH_<뒤>(정답). 정답이 없는 마지막 줄들은 뺀다.
# --clean 을 주면 정답까지의 실제 간격(원본 사이클 수·날짜)을 로그에만 적는다. csv에는 넣지 않는다.
# 실행: python -X utf8 make_dataset.py ../1_features 35 36 37 38 --clean <CS2_번호_clean.csv가 있는 폴더>
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Q_NOM = 1.1        # 정격 용량(Ah)
ID = ["cycle", "file", "file_cycle"]
FEAT = ["Qd", "Qc", "CE", "Vmean", "R", "CC", "CV", "Tdis", "dT3941", "Vrest", "Rdc", "relax"]


def make(path, ahead):
    # 글자 그대로 읽는다: 특징 값을 숫자로 바꿨다가 다시 쓰면서 끝자리가 달라지는 일을 막는다
    f = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    assert (f.cycle.astype(int).values == np.arange(1, len(f) + 1)).all(), "cycle 이 1부터 이어지지 않음"
    d = f[ID + FEAT].copy()
    d["SOH"] = (f.Qd.astype(float) / Q_NOM * 100).map("{:.4f}".format)
    d[f"SOH_{ahead}"] = d.SOH.shift(-ahead)          # 이 배터리 파일 안에서 ahead 줄 아래
    out = d.iloc[:-ahead]
    assert len(out) == len(f) - ahead and not out.isna().any().any() and not (out == "").any().any()
    return f, out


def gap_report(f, ahead, clean_path):
    use = ["source_file", "Cycle_Index", "global_cycle", "Date_Time"]
    r = pd.read_csv(clean_path, usecols=use, encoding="utf-8-sig", parse_dates=["Date_Time"])
    r["file"] = r.source_file.str.replace(r"\.xlsx$", "", regex=True)
    t = r.groupby("file", sort=False).Date_Time.agg(["first", "last"])
    rest = ((t["first"] - t["last"].shift()).dt.total_seconds() / 86400).fillna(0.0)    # 앞 파일 끝 ~ 이 파일 시작(일)
    k = r.groupby(["file", "Cycle_Index"], sort=False).agg(g=("global_cycle", "first"), t0=("Date_Time", "first"))
    assert k.g.is_monotonic_increasing and k.t0.is_monotonic_increasing and (k.g.diff().dropna() == 1).all()
    x = k.loc[list(zip(f.file, f.file_cycle.astype(int)))]
    g, t0 = x.g.values, x.t0.values
    fo = pd.Series(np.arange(len(t)), index=t.index).loc[f.file].values                 # 파일 순서
    n = len(f) - ahead
    dg = g[ahead:] - g[:n]
    days = (t0[ahead:] - t0[:n]) / np.timedelta64(1, "D")
    long = np.array([rest.values[a + 1:b + 1].max(initial=0.0) for a, b in zip(fo[:n], fo[ahead:])])
    i, j = int(dg.argmax()), int(days.argmax())
    print(f"정답까지 원본 사이클 간격: 정확히 {ahead} = {int((dg == ahead).sum())}줄 / {ahead} 초과 = {int((dg > ahead).sum())}줄"
          f" / 중앙값 {int(np.median(dg))} / 최대 {dg.max()} (cycle {i + 1} -> {i + 1 + ahead})")
    print("  간격별 줄 수:", {int(a): int(b) for a, b in zip(*np.unique(dg, return_counts=True))})
    print(f"정답까지 날짜 간격: 중앙값 {np.median(days):.1f}일 / 최대 {days.max():.1f}일 (cycle {j + 1} -> {j + 1 + ahead})")
    print(f"3일 넘게 빈 기간(앞 파일 끝 ~ 다음 파일 시작)을 건너는 줄: {int((long > 3).sum())}줄 / 건너는 빈 기간 최대 {long.max():.1f}일")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir", help="CS2_<번호>_features.csv 가 있는 폴더")
    ap.add_argument("batteries", nargs="+", help="배터리 번호 목록 (예: 35 36 37 38)")
    ap.add_argument("--ahead", type=int, default=50, help="몇 사이클(남은 줄) 뒤를 정답으로 할지 (기본 50)")
    ap.add_argument("--clean", help="CS2_<번호>_clean.csv 가 있는 폴더 (간격 로그용, 없으면 생략)")
    ap.add_argument("--out", default=HERE, help="출력 폴더")
    a = ap.parse_args()
    assert a.ahead > 0
    paths = {b: os.path.join(a.out, f"CS2_{b}_dataset.csv") for b in a.batteries}
    for p in paths.values():
        assert not os.path.exists(p), f"이미 있음(덮어쓰지 않음): {p}"
    for b in a.batteries:          # 배터리마다 따로 읽고 따로 정답을 만든다
        print("\n" + "=" * 70 + f"\nCS2_{b}\n" + "=" * 70)
        f, out = make(os.path.join(a.in_dir, f"CS2_{b}_features.csv"), a.ahead)
        print(f"줄 수 {len(f)} -> {len(out)} (정답이 없는 마지막 {a.ahead}줄 뺌) / 빈칸 0 / cycle 1~{out.cycle.iloc[-1]}")
        y = out[["SOH", f"SOH_{a.ahead}"]].astype(float)
        print("범위(%):", {c: (float(y[c].min()), float(y[c].max())) for c in y})
        if a.clean:
            gap_report(f, a.ahead, os.path.join(a.clean, f"CS2_{b}_clean.csv"))
        out.to_csv(paths[b], index=False, encoding="utf-8")
        print("저장:", paths[b])
