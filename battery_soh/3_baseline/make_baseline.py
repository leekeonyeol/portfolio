# =====================================================================
#  CALCE CS2 기준 모델 2개: 학습 없이 50사이클 뒤 SOH를 맞히는 단순한 예측
# =====================================================================
# 입력: <입력 폴더>\CS2_<번호>_dataset.csv (읽기만 함)
# 출력: CS2_<번호>_baseline.csv, baseline_scores.csv, baseline_<창 고르는 번호>.png (--out, 기본값은 이 스크립트 폴더)
# 기준 1: 예측 = 지금 SOH
# 기준 2: 예측 = 지금 SOH + (지금 줄을 포함한 최근 w줄의 cycle-SOH 최소제곱 기울기) x 50, w = 10·20·50
# 창 w 는 --pick 배터리(기본 35)의 RMSE 가 가장 작은 것 하나로 정한다.
# 38번은 마지막 채점용이라 --final-test 없이는 멈춘다.
# 실행: python -X utf8 make_baseline.py ../2_dataset 35 36 37
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
AHEAD = 50
WINDOWS = [10, 20, 50]
START = max(WINDOWS)      # 채점 시작 cycle: 세 창이 모두 답을 낼 수 있는 첫 줄
LOCKED = 38               # 마지막 채점용 배터리
MODELS = ["base1"] + [f"base2_w{w}" for w in WINDOWS]
Y = f"SOH_{AHEAD}"


def load(in_dir, b, final_test):
    if b == LOCKED and not final_test:
        sys.exit(f"멈춤: {LOCKED}번은 마지막 채점용이다. 파일을 읽지 않았다. 마지막 채점 때만 --final-test 를 붙인다.")
    d = pd.read_csv(os.path.join(in_dir, f"CS2_{b}_dataset.csv"), usecols=["cycle", "file", "SOH", Y],
                    dtype=str, keep_default_na=False, encoding="utf-8")
    assert d.file.str.startswith(f"CS2_{b}_").all(), "파일 이름과 안의 배터리가 다름"
    assert (d.cycle.astype(int).values == np.arange(1, len(d) + 1)).all(), "cycle 이 1부터 이어지지 않음"
    return d


def predict(cycle, soh):
    """지금까지의 cycle·SOH만 받는다. 정답 열은 받지 않는다."""
    out = {"base1": soh.copy()}
    for w in WINDOWS:
        p = np.full(len(soh), np.nan)
        if len(soh) >= w:
            x = np.lib.stride_tricks.sliding_window_view(cycle, w)      # i번째 창 = i ~ i+w-1 줄 -> 예측은 i+w-1 줄 것
            y = np.lib.stride_tricks.sliding_window_view(soh, w)
            dx = x - x.mean(axis=1, keepdims=True)
            slope = (dx * (y - y.mean(axis=1, keepdims=True))).sum(axis=1) / (dx ** 2).sum(axis=1)
            p[w - 1:] = soh[w - 1:] + slope * AHEAD
        out[f"base2_w{w}"] = p
    return out


def check_no_future(cycle, soh):
    """모든 줄 t에 대해: t 뒤의 SOH를 엉뚱한 값으로 바꿔도 t까지의 예측이 그대로인가"""
    ref = predict(cycle, soh)
    for t in range(len(soh) - 1):
        s = soh.copy()
        s[t + 1:] = -999.0
        new = predict(cycle, s)
        for m in MODELS:
            assert np.array_equal(ref[m][:t + 1], new[m][:t + 1], equal_nan=True), f"미래를 봄: {m}, 줄 {t + 1}"


def better(r1, r2):
    return "기준 1이" if r1 < r2 else "기준 2가"


def score(pred, y):
    e = pred - y
    return {"n": len(e), "RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(), "bias": e.mean()}


def draw(d, w, sc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    # 맑은 고딕 가는 글꼴(Semilight)이 먼저 잡히지 않게 보통 굵기 파일만 남긴다
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if not f.fname.lower().endswith("malgunsl.ttf")]
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 17})
    k = d[d.cycle >= START]
    x, m2 = k.cycle + AHEAD, f"base2_w{w}"
    r = {name: g.set_index("model").RMSE for name, g in sc.groupby("section")}
    r, hi, lo = r["전체"], r["SOH 80% 이상"], r["SOH 80% 미만"]
    fig, ax = plt.subplots(figsize=(13, 7.6), dpi=130)
    ax.grid(axis="y", color="#e3e3e3", lw=1)
    ax.set_axisbelow(True)
    ax.plot(x, k[m2], color="#257de0", lw=2, ls=(0, (6, 2)), label=f"기준 2: 최근 {w}사이클 기울기대로 (오차 {r[m2]:.2f}%p)")
    ax.plot(x, k.base1, color="#777777", lw=2.4, ls=(0, (1, 1.6)), label=f"기준 1: 지금과 같다 (오차 {r['base1']:.2f}%p)")
    ax.plot(x, k[Y], color="#191919", lw=2.6, label="정답: 실제 SOH")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower left", frameon=False, fontsize=17, handlelength=3.2)
    for c, name in [(Y, "정답"), ("base1", "기준 1"), (m2, "기준 2")]:
        ax.annotate(name, (x.iloc[-1], k[c].iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center", color="#191919")
    fig.suptitle(f"{d.battery.iloc[0]}번 배터리: 전체로는 {better(r['base1'], r[m2])} 정답에 더 가깝다",
                 x=0.075, y=0.975, ha="left", fontsize=23, fontweight="bold", color="#191919")
    ax.set_title(f"오차 = RMSE, 예측이 정답에서 벗어난 크기({len(k)}줄). 지금 SOH 80% 이상이면 기준 1 {hi['base1']:.2f}, 기준 2 {hi[m2]:.2f} / "
                 f"80% 미만이면 {lo['base1']:.2f}, {lo[m2]:.2f}", loc="left", fontsize=14.5, color="#555555", pad=12)
    ax.set_xlabel(f"맞히는 사이클 번호 (지금 사이클 + {AHEAD})", labelpad=10)
    ax.set_ylabel("SOH, 배터리 건강도 (%)")
    ax.set_xlim(x.min(), x.max() + 5)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors="#444444")
    fig.subplots_adjust(left=0.075, right=0.935, top=0.85, bottom=0.13)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir", help="CS2_<번호>_dataset.csv 가 있는 폴더")
    ap.add_argument("batteries", nargs="+", type=int, help="배터리 번호 목록 (예: 35 36 37)")
    ap.add_argument("--pick", type=int, default=35, help="기준 2의 창을 고르는 배터리 (기본 35)")
    ap.add_argument("--final-test", action="store_true", help=f"마지막 채점 때 딱 한 번만: {LOCKED}번을 허용")
    ap.add_argument("--out", default=HERE, help="출력 폴더")
    a = ap.parse_args()
    if a.pick == LOCKED:
        sys.exit(f"멈춤: {LOCKED}번으로는 창을 고르지 않는다.")
    if LOCKED in a.batteries and not a.final_test:      # 다른 배터리도 시작하기 전에 멈춘다
        load(a.in_dir, LOCKED, False)
    path = {b: os.path.join(a.out, f"CS2_{b}_baseline.csv") for b in a.batteries}
    p_score, p_fig = os.path.join(a.out, "baseline_scores.csv"), os.path.join(a.out, f"baseline_{a.pick}.png")
    for p in [*path.values(), p_score, p_fig]:
        assert not os.path.exists(p), f"이미 있음(덮어쓰지 않음): {p}"

    # --- 1. 예측
    res, text = {}, {}
    for b in dict.fromkeys([a.pick, *a.batteries]):
        raw = load(a.in_dir, b, a.final_test)
        cyc, soh = raw.cycle.astype(float).values, raw.SOH.astype(float).values
        check_no_future(cyc, soh)
        pred = {m: np.round(p, 4) for m, p in predict(cyc, soh).items()}      # 저장하는 자릿수로 채점한다
        res[b] = pd.DataFrame({"battery": b, "cycle": raw.cycle.astype(int), "file": raw.file, "SOH": soh, Y: raw[Y].astype(float), **pred})
        text[b] = raw[["cycle", "SOH", Y]].assign(**{m: ["" if np.isnan(v) else f"{v:.4f}" for v in pred[m]] for m in MODELS})
    print("미래를 안 보는지: 모든 줄에서 그 줄 뒤의 SOH를 바꿔도 예측이 그대로 (assert 통과)", {b: len(d) for b, d in res.items()})

    # --- 2. 창 고르기: --pick 배터리의 RMSE 하나로만
    kp = res[a.pick][res[a.pick].cycle >= START]
    pick = {w: score(kp[f"base2_w{w}"], kp[Y])["RMSE"] for w in WINDOWS}
    best = min(pick, key=pick.get)
    print(f"\n창 고르기({a.pick}번, cycle {START} 이상 {len(kp)}줄 RMSE %p):", {w: round(float(v), 4) for w, v in pick.items()}, f"-> 고른 창 w = {best}")

    # --- 3. 채점
    rows = []
    for b in a.batteries:
        k = res[b][res[b].cycle >= START]
        assert not k.isna().any().any()
        for name, s in [("전체", k), ("SOH 80% 이상", k[k.SOH >= 80]), ("SOH 80% 미만", k[k.SOH < 80])]:
            rows += [{"battery": b, "model": m, "section": name, **score(s[m], s[Y])} for m in MODELS]
    sc = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"\n점수(%p, cycle {START} 이상, 구간은 지금 SOH 기준, bias = 예측 - 정답):")
    print(sc.round(3).to_string(index=False))
    print("\n참고: 기준 1을 모든 줄(cycle 1부터)로 채점")
    for b in a.batteries:
        print(" ", b, {k: round(float(v), 3) for k, v in score(res[b].base1, res[b][Y]).items()})
    print("\n자르지 않은 예측 중 범위를 벗어난 줄 수(모든 줄, 100% 넘음 / 0% 아래):")
    for b in a.batteries:
        print(" ", b, {m: (int((res[b][m] > 100).sum()), int((res[b][m] < 0).sum())) for m in MODELS}, "/ 정답", int((res[b][Y] > 100).sum()), int((res[b][Y] < 0).sum()))

    m2 = f"base2_w{best}"
    print(f"\n100사이클씩 나눈 RMSE(%p), 기준 1 / 기준 2(w={best}) / 그 구간의 지금 SOH:")
    for b in a.batteries:
        k = res[b][res[b].cycle >= START]
        for lo, s in k.groupby((k.cycle - 1) // 100 * 100):
            r1, r2 = score(s.base1, s[Y])["RMSE"], score(s[m2], s[Y])["RMSE"]
            print(f"  {b} cycle {int(s.cycle.min()):4d}~{int(s.cycle.max()):4d}  {r1:6.2f} / {r2:6.2f}  {better(r1, r2)} 나음  SOH {s.SOH.iloc[0]:.1f}->{s.SOH.iloc[-1]:.1f}")

    # --- 4. 저장
    print()
    for b in a.batteries:
        text[b].to_csv(path[b], index=False, encoding="utf-8")
        print("저장:", path[b], len(text[b]), "줄")
    sc.round(4).to_csv(p_score, index=False, encoding="utf-8-sig")
    print("저장:", p_score, len(sc), "줄")
    if a.pick in a.batteries:
        draw(res[a.pick], best, sc[sc.battery == a.pick], p_fig)
        print("저장:", p_fig)
