# =====================================================================
#  CINECA M100 2021년 7월 — 연습 구간 원본의 시각·간격·중복 점검
# =====================================================================
# 입력: data/dev/ (시험 구간은 읽지 않는다)   출력: dev_result/dev_check.csv
# 실행: python -X utf8 check_dev.py
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
rows = []
for p in sorted((HERE / "data" / "dev").glob("*/*.parquet")):
    if p.stem == "ambient":
        continue
    d = pd.read_parquet(p)
    key = [k for k in ("panel", "device") if k in d]
    d = d.sort_values(key + ["timestamp"])
    g = d.groupby(key)["timestamp"] if key else d["timestamp"]
    gap = g.diff().dt.total_seconds().dropna()
    rows.append([p.parent.name, p.stem, len(d), d["timestamp"].min(), d["timestamp"].max(), gap.median(),
                 round(gap.max() / 60, 1), int(d.duplicated(key + ["timestamp"]).sum()), int(d["value"].isna().sum())])

# 서버 흡입 온도(약 1억 행)는 날짜별로 모아 같은 서버·같은 초가 겹치는지 센다
src, code, days = pq.ParquetFile(HERE / "data/dev/ipmi_pub/ambient.parquet"), {}, {}
lo = hi = None
for i in range(src.num_row_groups):
    d = src.read_row_group(i).to_pandas()
    if d.empty:
        continue
    lo, hi = min(lo or d.timestamp.min(), d.timestamp.min()), max(hi or d.timestamp.max(), d.timestamp.max())
    sec = (d["timestamp"].dt.as_unit("s").astype("int64") - 1625097600).to_numpy()   # 7/1 00:00 UTC부터
    node = d["node"].map(lambda k: code.setdefault(k, len(code))).to_numpy()
    k = ((sec % 86400) * 1000 + node).astype("int32")
    for day in np.unique(sec // 86400):
        days.setdefault(int(day), []).append(k[sec // 86400 == day])
dup = sum(len(x) - len(np.unique(x)) for x in (np.concatenate(v) for v in days.values()))
rows.append(["ipmi_pub", "ambient", src.metadata.num_rows, lo, hi, None, None, int(dup), 0])
out = pd.DataFrame(rows, columns=["plugin", "metric", "rows", "start", "end", "gap_median_s", "gap_max_min", "dup", "null"])
out.to_csv(HERE / "dev_result/dev_check.csv", index=False, encoding="utf-8-sig")
print(out.groupby("plugin").agg(n=("metric", "size"), rows=("rows", "sum"), start=("start", "min"), end=("end", "max"),
      gap_min=("gap_median_s", "min"), gap_max=("gap_median_s", "max"), longest=("gap_max_min", "max"), dup=("dup", "sum")).to_string())
print(out[out["dup"] > 0].to_string())
