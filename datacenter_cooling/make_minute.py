# =====================================================================
#  CINECA M100 2021년 7월 — 1분 표 만들기
# =====================================================================
# 입력: data/<구간>/ (split_raw.py가 나눈 것)
# 출력: data/<구간>_minute/cdz.parquet       공조기별 (1분 × 6대)
#       data/<구간>_minute/facility.parquet  냉각수·전력·날씨·서버 흡입 온도 (1분에 한 줄)
# 측정값은 1분 평균, 설정값은 그 1분의 마지막 값, 경보·운전 상태는 1분 안에 한 번이라도 켜졌으면 1.
# 전력(약 61초 간격)은 2분까지, 날씨(10~20분 간격)는 30분까지만 앞의 값을 이어 쓴다. 뒤의 값은 쓰지 않는다.
# 그 밖의 빈 칸은 채우지 않는다.
# 실행: python -X utf8 make_minute.py dev
#       시험 구간은 채점할 때 한 번만: make_minute.py test_locked --final-test
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
part = sys.argv[1]
if part == "test_locked" and "--final-test" not in sys.argv:
    raise SystemExit("시험 구간은 잠겨 있다. 채점할 때만 --final-test를 붙인다")
SRC, OUT = HERE / "data" / part, HERE / "data" / f"{part}_minute"
if OUT.exists():
    raise SystemExit(f"이미 있어서 멈춘다: {OUT}")
START = pd.Timestamp("2021-07-01" if part == "dev" else "2021-07-25", tz="UTC")
END = pd.Timestamp("2021-07-25" if part == "dev" else "2021-08-01", tz="UTC")
GRID = pd.date_range(START, END, freq="1min", inclusive="left", name="minute")

VERTIV = {  # 원래 이름: (새 이름, 모으는 법)
    "Supply_Air_Temperature": ("supply_c", "mean"),
    "Supply_Air_Temperature_Set_Point": ("supply_sp_c", "last"),
    "Return_Air_Temperature": ("return_c", "mean"),
    "Actual_Return_Air_Temperature_Set_Point": ("return_sp_c", "last"),
    "Compressor_Utilization": ("comp_pct", "mean"),
    "Fan_Speed": ("fan_pct", "mean"),
    "Free_Cooling_Valve_Open_Position": ("fc_valve_pct", "mean"),
    "Free_Cooling_Fluid_Temperature": ("fc_fluid_c", "mean"),
    "Free_Cooling_Status": ("fc_on", "max"),
    "Filter_Pressure_Drop": ("filter_pa", "mean"),
    "Return_Humidity": ("return_rh_pct", "mean"),
}
WATER = {  # 실제로 제어하는 판넬 Q101만 쓴다. 값 ÷ 나누는 수 = 단위 값
    "Temp_mandata": ("water_supply_c", "mean", 10),
    "Temp_ritorno": ("water_return_c", "mean", 10),
    "Set_temperatura": ("water_sp_c", "last", 10),
    "Max_t_mandata": ("water_alarm_line_c", "last", 10),
    "Portata_attiva": ("flow_m3h", "mean", 10),
    "Pos_valvola1": ("valve1_pct", "mean", 100),
    "Pos_valvola_2": ("valve2_pct", "mean", 100),
    "Cmd_valvola_1": ("valve_cmd_pct", "mean", 100),
    "Rif_inverter": ("pump_cmd_pct", "mean", 100),
    "Alm_max_t_mandata": ("alm_water_supply_hot", "max", 1),
    "Alm_max_t_ritorno": ("alm_water_return_hot", "max", 1),
    "Alm_min_portata": ("alm_flow_low", "max", 1),
    "Alm_max_portata": ("alm_flow_high", "max", 1),
    "Allarme_presente": ("alm_any", "max", 1),
    "Alm_TY141": ("alm_valve_ty141", "max", 1),
}
POWER = {"Tot_ict": "it_kw", "Tot_cdz": "cdz_kw", "Tot_chiller": "chiller_kw",
         "Tot_qpompe": "pump_kw", "Tot": "total_kw"}


def read(plugin, metric, **kw):
    d = pd.read_parquet(SRC / plugin / f"{metric}.parquet", **kw).sort_values("timestamp")
    d["minute"] = d["timestamp"].dt.floor("min")
    return d


def carry(s, minutes):
    """앞의 값만 이어 쓴다. 단위는 그대로."""
    return s.reindex(GRID).ffill(limit=minutes)


cdz = pd.concat({new: read("vertiv_pub", old).groupby(["device", "minute"])["value"].agg(how)
                 for old, (new, how) in VERTIV.items()}, axis=1)
units = sorted(cdz.index.get_level_values("device").unique())
cdz = cdz.reindex(pd.MultiIndex.from_product([units, GRID], names=["device", "minute"]))
kw = read("logics_pub", "Potenza", filters=[("panel", "==", "qe-cdz-f")])
kw = kw[kw["device"].isin(units)].groupby(["device", "minute"])["value"].mean()
have = set(kw.index.get_level_values("device"))      # 전력계가 없는 공조기는 멈추지 않고 빈칸으로 둔다
cdz["power_kw"] = pd.concat({u: carry(kw[u], 2) if u in have else pd.Series(np.nan, index=GRID) for u in units}, names=["device"])

fac = {}
for old, (new, how, div) in WATER.items():
    d = read("schneider_pub", old, filters=[("panel", "==", "Q101")])
    fac[new] = d.groupby("minute")["value"].agg(how) / div
for old, new in POWER.items():
    fac[new] = carry(read("logics_pub", old).groupby("minute")["value"].mean(), 2)
for old, new in {"temp": "outdoor_c", "humidity": "outdoor_rh_pct"}.items():
    fac[new] = carry(read("weather_pub", old).groupby("minute")["value"].mean(), 30)
fac = pd.DataFrame(fac).reindex(GRID)

# 서버 흡입 온도: 서버마다 1분 평균을 먼저 내고, 서버들의 가운데 값·상위 5%·최고를 적는다
src = pq.ParquetFile(SRC / "ipmi_pub" / "ambient.parquet")
code, odd, n_raw = {}, 0, 0
t0 = int(START.timestamp() // 60)
total = np.zeros((len(GRID), 1100), "float32")
count = np.zeros((len(GRID), 1100), "uint8")
for i in range(src.num_row_groups):
    d = src.read_row_group(i).to_pandas()
    n_raw += len(d)
    bad = ~d["value"].between(5, 60)          # 전산실 서버 흡입 온도로 불가능한 값
    odd += int(bad.sum())
    d = d[~bad]
    if d.empty:                               # 나눌 때 한쪽이 통째로 빈 조각
        continue
    assert d["node"].notna().all()
    node = d["node"].map(lambda k: code.setdefault(k, len(code))).to_numpy()
    m = (d["timestamp"].dt.as_unit("s").astype("int64") // 60 - t0).to_numpy()
    np.add.at(total, (m, node), d["value"].to_numpy())
    np.add.at(count, (m, node), 1)
total[count == 0] = np.nan
mean = total[:, :len(code)] / np.maximum(count[:, :len(code)], 1)
seen = (count[:, :len(code)] > 0).sum(axis=1)
ok = seen > 0
for name, q in (("server_in_med_c", 50), ("server_in_p95_c", 95), ("server_in_max_c", 100)):
    fac[name] = np.nan
    fac.loc[ok, name] = np.nanpercentile(mean[ok], q, axis=1)
fac["server_n"] = seen

assert not cdz.index.duplicated().any() and not fac.index.duplicated().any()
assert len(fac) == len(GRID) and len(cdz) == len(GRID) * len(units)
OUT.mkdir(parents=True)
cdz.to_parquet(OUT / "cdz.parquet")
fac.to_parquet(OUT / "facility.parquet")
print("공조기 표", cdz.shape, "/ 시설 표", fac.shape, "/ 서버", len(code), "대")
print("서버 흡입 온도 원본", n_raw, "행 중 5~60도 밖", odd, "행 제외")
print("빈 칸 수(공조기)\n", cdz.isna().sum().to_string())
print("빈 칸 수(시설)\n", fac.isna().sum().to_string())
