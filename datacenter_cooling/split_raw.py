# =====================================================================
#  CINECA M100 2021년 7월 — 연습 구간과 시험 구간 나누기
# =====================================================================
# 입력: data/raw/*.part.tar (받은 원본 조각. 풀지 않고 바로 읽는다)
# 출력: data/dev/<플러그인>/<항목>.parquet          2021-07-25 00:00 UTC 전
#       data/test_locked/<플러그인>/<항목>.parquet  그 뒤 (잠금. 행 수와 빈 값 수만 센다)
#       dev_result/split_counts.csv                 항목별 행 수·빈 값 수
# 시험 구간의 값·시각은 화면에 찍지 않는다.
# 실행: python -X utf8 split_raw.py
import datetime as dt
import io
import re
import tarfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
RAW, DEV, LOCK = HERE / "data" / "raw", HERE / "data" / "dev", HERE / "data" / "test_locked"
CUT = pa.scalar(dt.datetime(2021, 7, 25, tzinfo=dt.timezone.utc), pa.timestamp("ms", tz="UTC"))
# 시설 전체 합계와 전력만 쓴다. 나머지 logics 항목(전류·전압·역률 등)은 원본에만 둔다
LOGICS = {"Tot", "Tot_ict", "Tot_cdz", "Tot_chiller", "Tot_qpompe", "Tot_servizi", "Pue", "pue",
          "pit", "pt", "Potenza", "Bad_values", "Comlost"}

if DEV.exists() or LOCK.exists():
    raise SystemExit("이미 나눈 폴더가 있어서 멈춘다")

rows = []
for tar in sorted(RAW.glob("*.tar")):
    with tarfile.open(tar) as tf:
        for m in tf:
            if not m.isfile():
                continue
            plugin, metric = re.search(r"plugin=([^/]+)/metric=([^/]+)/", m.name).groups()
            if plugin == "logics_pub" and metric not in LOGICS:
                continue
            # 윈도우는 Pue와 pue를 같은 파일로 보므로 이름을 바꾼다
            fname = {"pue": "pue_small"}.get(metric, metric.replace("PLC_PLC_Q101.", "")) + ".parquet"
            src = pq.ParquetFile(io.BytesIO(tf.extractfile(m).read()))
            n = {"dev": [0, 0], "test": [0, 0]}
            outs = {}
            for i in range(src.num_row_groups):          # 큰 파일도 조각씩 읽는다
                t = src.read_row_group(i)
                before = pc.less(t["timestamp"], CUT)
                for part, mask, root in (("dev", before, DEV), ("test", pc.invert(before), LOCK)):
                    x = t.filter(mask)
                    n[part][0] += x.num_rows
                    n[part][1] += x["value"].null_count
                    if part not in outs:
                        (root / plugin).mkdir(parents=True, exist_ok=True)
                        outs[part] = pq.ParquetWriter(root / plugin / fname, x.schema, write_statistics=False)
                    outs[part].write_table(x)
            for w in outs.values():
                w.close()
            total = src.metadata.num_rows
            assert n["dev"][0] + n["test"][0] == total, metric
            rows.append([plugin, metric, total, *n["dev"], *n["test"]])
out = pd.DataFrame(rows, columns=["plugin", "metric", "rows", "dev_rows", "dev_null", "test_rows", "test_null"])
out.to_csv(HERE / "dev_result/split_counts.csv", index=False, encoding="utf-8-sig")
print(out.groupby("plugin").agg(metrics=("metric", "size"), rows=("rows", "sum"), dev=("dev_rows", "sum"),
      dev_null=("dev_null", "sum"), test=("test_rows", "sum"), test_null=("test_null", "sum")).to_string())
