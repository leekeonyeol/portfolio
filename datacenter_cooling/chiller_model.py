# =====================================================================
#  냉동기 전력의 평소 값 예측 — 시간 순서 검증과 신호 선 고르기 (연습 구간만)
# =====================================================================
# 정한 것: README "냉동기 전력 모델". 입력: data/dev_minute/
# 출력: model/cv_table.csv, leak_table.csv, threshold_table.csv, settings.json, chiller_model.joblib
#       data/dev_minute/chiller_forward.csv  검증 구간의 예측과 차이(1분)
# 실행: python -X utf8 chiller_model.py
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as sc

SEED = 42
TARGET = "chiller_kw"
INPUTS = ["outdoor_c", "outdoor_1h_c", "outdoor_rh_pct", "it_kw", "it_1h_kw", "water_sp_c", "hour_sin", "hour_cos"]
SKIP = [("2021-07-05 23:57", "2021-07-06 01:00"), ("2021-07-20 07:38", "2021-07-20 14:41")]  # 배울 때만 뺀다
AFTER_CHANGE = 30     # 설정값이 바뀐 분부터 이만큼은 신호 꺼짐
SP_ALARM, IMP_ALARM = 0.95, 0.50
FOLDS = [(pd.Timestamp(f"2021-07-{d:02d}", tz="UTC"), pd.Timestamp(f"2021-07-{d:02d}", tz="UTC") + pd.Timedelta("4D"))
         for d in (5, 9, 13, 17, 21)]


def features(f):
    """그 분까지의 값만 쓴다."""
    x = f[["outdoor_c", "outdoor_rh_pct", "it_kw", "water_sp_c"]].copy()
    x["outdoor_1h_c"] = f["outdoor_c"].rolling(60, min_periods=30).mean()
    x["it_1h_kw"] = f["it_kw"].rolling(60, min_periods=30).mean()
    t = f.index.tz_convert("Europe/Rome")
    ang = 2 * np.pi * (t.hour + t.minute / 60) / 24
    x["hour_sin"], x["hour_cos"] = np.sin(ang), np.cos(ang)
    return x[INPUTS]


def after_change(f, cdz):
    """물 설정값이나 공조기 환기 설정값이 바뀐 분부터 AFTER_CHANGE분은 참."""
    sp = pd.concat([f["water_sp_c"], cdz["return_sp_c"].unstack("device")], axis=1).ffill()
    changed = (sp.diff().abs() > 0.05).any(axis=1)
    return changed.astype(int).rolling(AFTER_CHANGE, min_periods=1).max().astype(bool)


def residual_signal(resid, mask, line):
    """차이가 위든 아래든 line kW 이상이고, 설정값이 막 바뀐 때가 아니다. 빈 값은 꺼짐."""
    return (resid.abs() >= line) & ~mask


def candidates():
    out = {"선형회귀": lambda: make_pipeline(StandardScaler(), LinearRegression())}
    for leaf in (20, 100, 300):
        out[f"RandomForest 잎{leaf}"] = lambda leaf=leaf: RandomForestRegressor(
            300, min_samples_leaf=leaf, random_state=SEED, n_jobs=4)
    return out


def forward(make, x, y, usable, cols=INPUTS):
    """앞을 배우고 뒤 4일을 맞힌다. 다섯 번의 예측을 이어 붙인다."""
    pred, rows, last = pd.Series(np.nan, index=y.index), [], None
    for k, (a, b) in enumerate(FOLDS, 1):
        tr = usable & (y.index < a)
        va = (y.index >= a) & (y.index < b) & x[cols].notna().all(axis=1) & y.notna()
        m = make().fit(x.loc[tr, cols], y[tr])
        pred[va] = m.predict(x.loc[va, cols])
        rows.append({"fold": k, "train_rows": int(tr.sum()), "val_rows": int(va.sum()),
                     "train_mae": (y[tr] - m.predict(x.loc[tr, cols])).abs().mean(), "val_mae": (y[va] - pred[va]).abs().mean(),
                     "median_mae": (y[va] - y[tr].median()).abs().mean(), "yesterday_mae": (y[va] - y.shift(1440)[va]).abs().mean()})
        last = (m, x.loc[va, cols], y[va])
    return pred, pd.DataFrame(rows), last


if __name__ == "__main__":
    OUT = HERE / "model"
    if OUT.exists():
        raise SystemExit("model 폴더가 이미 있어서 멈춘다")
    src = HERE / "data" / "dev_minute"
    f, cdz = pd.read_parquet(src / "facility.parquet"), pd.read_parquet(src / "cdz.parquet")
    assert f.index.max() < pd.Timestamp("2021-07-25", tz="UTC")
    x, y = features(f), f[TARGET]
    usable = x.notna().all(axis=1) & y.notna()
    for a, b in SKIP:
        usable &= ~((f.index >= pd.Timestamp(a, tz="UTC")) & (f.index <= pd.Timestamp(b, tz="UTC")))
    print("배울 수 있는 줄", int(usable.sum()), "/", len(f))

    tables, preds, lasts = [], {}, {}
    for name, make in candidates().items():
        preds[name], tab, lasts[name] = forward(make, x, y, usable)
        tables.append(tab.assign(model=name))
    cv = pd.concat(tables)
    mean = cv.groupby("model")[["train_mae", "val_mae", "median_mae", "yesterday_mae"]].agg(["mean", "std"]).round(1)
    print(cv.round(1).to_string(index=False), "\n", mean.to_string())
    best = cv.groupby("model")["val_mae"].mean().idxmin()
    m = cv[cv["model"] == best]
    passed = bool(m["val_mae"].mean() < min(m["median_mae"].mean(), m["yesterday_mae"].mean()))
    print("고른 모델:", best, "/ 합격선:", "통과" if passed else "미달")

    # 누수 숫자 경보
    sp = x[usable].corrwith(y[usable], method="spearman")
    model, xv, yv = lasts[best]
    imp = permutation_importance(model, xv, yv, scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED)
    share = pd.Series(np.clip(imp.importances_mean, 0, None), index=INPUTS)
    share = share / share.sum()
    leak = pd.DataFrame({"spearman": sp.round(3), "perm_share": share.round(3)})
    leak["alarm"] = (leak["spearman"].abs() >= SP_ALARM) | (leak["perm_share"] > IMP_ALARM)
    leak["val_mae_without"] = [round(forward(candidates()[best], x, y, usable, [c for c in INPUTS if c != v])[1]["val_mae"].mean(), 1)
                               for v in INPUTS]
    print("\n누수 숫자 경보\n", leak.to_string())

    # 신호 선: 검증 구간 20일에서 한도를 지키는 가장 낮은 값
    pred = preds[best]
    resid = y - pred
    val = f.index >= FOLDS[0][0]
    mask = after_change(f, cdz)
    rows = []
    for line in range(5, 305, 5):
        r = sc.evaluate(residual_signal(resid, mask, line)[val], f[val])
        rows.append([line, r["n"], r["false"], r["false_seen_0705"], r["allowed"], r["in_limit"]])
    th = pd.DataFrame(rows, columns=["line_kw", "alarms", "false", "false_seen_0705", "allowed", "in_limit"])
    keep = th["in_limit"][::-1].cummin()[::-1].astype(bool)
    line = int(th.loc[keep, "line_kw"].min())
    print("\n신호 선", line, "kW\n", th[th["line_kw"] % 20 == 0].to_string(index=False))

    final = candidates()[best]().fit(x[usable], y[usable])
    OUT.mkdir()
    cv.round(3).to_csv(OUT / "cv_table.csv", index=False, encoding="utf-8-sig")
    leak.to_csv(OUT / "leak_table.csv", encoding="utf-8-sig", index_label="input")
    th.to_csv(OUT / "threshold_table.csv", index=False, encoding="utf-8-sig")
    joblib.dump(final, OUT / "chiller_model.joblib")
    pd.DataFrame({"chiller_kw": y, "pred_kw": pred, "resid_kw": resid, "after_change": mask}).to_csv(src / "chiller_forward.csv")
    rng = x[usable].agg(["min", "max"]).round(3)
    json.dump({"model": best, "inputs": INPUTS, "line_kw": line, "after_change_min": AFTER_CHANGE, "direction": "양쪽",
               "seed": SEED, "cv_val_mae": round(m["val_mae"].mean(), 2), "passed": passed, "train_rows": int(usable.sum()),
               "train_range": {c: [float(rng.loc["min", c]), float(rng.loc["max", c])] for c in INPUTS},
               "facility_sha256": hashlib.sha256((src / "facility.parquet").read_bytes()).hexdigest()},
              open(OUT / "settings.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
