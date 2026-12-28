# =====================================================================
#  마지막 채점: 기준 1, 기준 2, 신경망 λ=0, 고른 모델을 같은 줄에서 견준다
# =====================================================================
# 저장된 가중치와 정규화 값을 그대로 쓴다. 여기서는 아무것도 학습하거나 고르지 않는다.
# 38번은 --final-test 가 있어야 읽고, 결과 파일이 하나라도 있으면 멈춘다(두 번 채점 방지).
# 연습: python -X utf8 score_final.py 35 --out <임시 폴더>
# 채점: python -X utf8 score_final.py 38 --final-test
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "4_pinn", "models")
LOCKED, AHEAD, START, WINDOW, SEEDS = 38, 50, 50, 50, [0, 1, 2]
X_COLS = ["Qd", "Qc", "CE", "Vmean", "R", "CC", "CV", "Tdis", "dT3941", "Vrest", "Rdc", "relax"]
NAMES = {"base1": "기준 1", "base2": "기준 2", "lambda0": "λ=0", "best": "고른 모델"}
KNEE = "12_23_10"      # 급히 닳기 시작하는 구간: 2010-12-20에 시작한 파일
HASH = {"best_seed0.npz": "6e6bb5a8", "best_seed1.npz": "ff5d81a8", "best_seed2.npz": "8bf9dc98",
        "lambda0_seed0.npz": "bbbfe3cd", "lambda0_seed1.npz": "6bf6148b", "lambda0_seed2.npz": "c927bbfb", "settings.json": "3c2cb157",
        "CS2_38_dataset.csv": "1612be59", "CS2_38_features.csv": "b1bed7ca"}


def f_data(b):
    return os.path.join(ROOT, "2_dataset", f"CS2_{b}_dataset.csv")


def f_feat(b):
    return os.path.join(ROOT, "1_features", f"CS2_{b}_features.csv")


def check_hash(b):
    for p in [*(os.path.join(MODELS, k) for k in HASH if not k.startswith("CS2_")), f_data(b), f_feat(b)]:
        with open(p, "rb") as f:
            h, want = hashlib.sha256(f.read()).hexdigest()[:8], HASH.get(os.path.basename(p))
        assert want is None or h == want, f"파일이 바뀜: {p} {h} (받은 값 {want})"
    return "모델 7개와 데이터 해시가 정해 둔 값과 같음" if b == LOCKED else "모델 7개 해시가 정해 둔 값과 같음"


def rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def base2(cycle, soh):
    """지금 SOH + 최근 50줄(지금 줄 포함)의 최소제곱 기울기 x 50. 기준 모델 파일과 같게 소수 넷째 자리까지"""
    p = np.full(len(soh), np.nan)
    for i in range(WINDOW - 1, len(soh)):
        x, y = cycle[i - WINDOW + 1:i + 1], soh[i - WINDOW + 1:i + 1]
        dx = x - x.mean()
        p[i] = soh[i] + (dx * (y - y.mean())).sum() / (dx ** 2).sum() * AHEAD
    return np.round(p, 4)


def net(name, seed, X, s):
    """12 -> 32 -> 32 -> 2, tanh. 앞 열이 50줄 뒤 SOH, 뒤 열이 50줄 뒤 R"""
    with np.load(os.path.join(MODELS, f"{name}_seed{seed}.npz")) as z:
        h = (X - np.array(s["x_mean"])) / np.array(s["x_std"])
        h = np.tanh(h @ z["W1"] + z["b1"])
        h = np.tanh(h @ z["W2"] + z["b2"])
        return (h @ z["W3"] + z["b3"]) * np.array(s["y_std"]) + np.array(s["y_mean"])


def fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if not f.fname.lower().endswith("malgunsl.ttf")]
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 17})
    return plt


def clean_axes(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors="#444444")
    ax.set_axisbelow(True)


def draw_lines(b, x, y, pred, sc, head, path):
    plt = fig_setup()
    fig, ax = plt.subplots(figsize=(13, 8), dpi=130)
    ax.grid(axis="y", color="#e3e3e3", lw=1)
    ax.plot(x, pred["base2"][0], color="#8a8a8a", lw=2.2, ls=(0, (1, 1.5)), label=f"기준 2: 최근 기울기대로 (오차 {sc['base2']:.2f}%p)")
    ax.plot(x, np.mean(pred["lambda0"], axis=0), color="#5a5a5a", lw=1.8, ls=(0, (7, 2, 1.5, 2)), label=f"신경망, 벌점 없음 λ=0 (오차 {sc['lambda0']:.2f}%p)")
    ax.plot(x, np.mean(pred["best"], axis=0), color="#257de0", lw=2.6, ls=(0, (6, 1.6)), label=f"신경망, 고른 모델 λ1=100 λ2=100 (오차 {sc['best']:.2f}%p)")
    ax.plot(x, y, color="#191919", lw=2.8, label="정답: 실제 SOH")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower left", frameon=False, fontsize=16.5, handlelength=3.2)
    fig.suptitle(head, x=0.075, y=0.975, ha="left", fontsize=22, fontweight="bold")
    ax.set_title(f"오차 = RMSE(작을수록 좋음), {len(y)}줄. 신경망 선은 시드 3개 예측의 평균, 오차는 시드 3개 RMSE의 평균", loc="left", fontsize=14.5, color="#555555", pad=12)
    ax.set_xlabel(f"맞히는 사이클 번호 (지금 사이클 + {AHEAD})", labelpad=10)
    ax.set_ylabel("SOH, 배터리 건강도 (%)")
    ax.set_xlim(x.min(), x.max() + 5)
    clean_axes(ax)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_bars(b, sc, seeds, n, head, path):
    plt = fig_setup()
    fig, ax = plt.subplots(figsize=(12.5, 8), dpi=130)
    lab = {"base1": "기준 1\n지금과 같다", "base2": "기준 2\n최근 기울기대로", "lambda0": "신경망 λ=0\n벌점 없음", "best": "고른 모델\nλ1=100, λ2=100"}
    col = {"base1": "#d0d0d0", "base2": "#6f6f6f", "lambda0": "#6f6f6f", "best": "#257de0"}
    top = max(sc.values())
    ax.grid(axis="y", color="#e9e9e9", lw=1)
    for i, m in enumerate(lab):
        ax.bar(i, sc[m], width=0.52, color=col[m])
        ax.text(i, sc[m] / 2, f"{sc[m]:.2f}%p", ha="center", va="center", fontsize=25, fontweight="bold", color="#191919" if m == "base1" else "white")
        if m in seeds:
            ax.scatter(i + np.array([-0.1, 0, 0.1]), seeds[m], s=70, color="white", edgecolor="#191919", linewidth=1.6, zorder=4)
    for m, i in [("base2", 1), ("lambda0", 2)]:
        ax.plot([i + 0.26, 3.42], [sc[m]] * 2, color="#555555", lw=1.5, ls=(0, (6, 4)), zorder=3)
    ax.text(3.42, max(sc["base2"], sc["lambda0"], sc["best"]) + top * 0.03, "점선 = 이겨야 할 두 상대의 오차\n두 점선보다 모두 낮으면 성공", ha="right", va="bottom", fontsize=16,
            color="#333333", bbox=dict(facecolor="white", edgecolor="none", pad=3))
    ax.set_xticks(range(4), lab.values(), fontsize=18)
    ax.set_ylabel("SOH 예측 오차, RMSE (%p)", labelpad=12)
    ax.set_ylim(0, max(top * 1.08, max(sc["base2"], sc["lambda0"], sc["best"]) + top * 0.17))
    ax.set_xlim(-0.45, 3.45)
    fig.suptitle(head, x=0.085, y=0.975, ha="left", fontsize=22, fontweight="bold")
    ax.set_title(f"{b}번 배터리 {n}줄. 막대가 낮을수록 좋다. 동그라미는 시드 3개 각각의 오차, 막대는 그 평균", loc="left", fontsize=14.5, color="#555555", pad=12)
    clean_axes(ax)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.86, bottom=0.12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("battery", type=int)
    ap.add_argument("--final-test", action="store_true", help="38번 마지막 채점. 딱 한 번만")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    b = a.battery
    if b == LOCKED and not a.final_test:
        sys.exit(f"멈춤: {LOCKED}번은 --final-test 가 있어야 읽는다. 파일을 읽지 않았다.")
    if b != LOCKED and os.path.abspath(a.out) == HERE:
        sys.exit("멈춤: 연습은 --out 으로 다른 폴더에 한다.")
    if b == LOCKED and os.path.abspath(a.out) != HERE:
        sys.exit("멈춤: 마지막 채점 결과는 이 스크립트 폴더에만 둔다.")
    out = {k: os.path.join(a.out, v) for k, v in {"log": "final_log.txt", "score": "final_scores.csv", "pred": f"CS2_{b}_predictions.csv",
                                                  "line": f"final_{b}.png", "bar": "final_bar.png"}.items()}
    for p in out.values():
        if os.path.exists(p):
            sys.exit(f"멈춤: 이미 채점했다. {p}")
    if b == LOCKED:
        with open(os.path.join(HERE, "README.md"), encoding="utf-8") as f:
            assert "채점 전에 정한 것" in f.read(), "README에 규칙을 먼저 적는다"

    def log(t=""):
        print(t)
        with open(out["log"], "a", encoding="utf-8", newline="\n") as f:
            f.write(str(t) + "\n")

    # --- 1. 여는 순간부터 로그에 남긴다
    log(f"[{b}번 채점 시작] {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  numpy {np.__version__}, pandas {pd.__version__}")
    log("채점 전: " + check_hash(b))
    with open(os.path.join(MODELS, "settings.json"), encoding="utf-8") as f:
        s = json.load(f)
    assert s["x_cols"] == X_COLS and s["best_lambda"] == [100, 100] and s["train"] == [36, 37]
    d, ft = pd.read_csv(f_data(b)), pd.read_csv(f_feat(b))
    N = len(d)
    assert ft.file.str.startswith(f"CS2_{b}_").all() and len(ft) == N + AHEAD and (ft[X_COLS][:N].values == d[X_COLS].values).all()
    assert (d.cycle.values == np.arange(1, N + 1)).all() and not d.isna().any().any()

    # --- 2. 예측
    X_all = ft[X_COLS].values
    o = {m: [net(m, k, X_all, s) for k in SEEDS] for m in ("lambda0", "best")}
    k = d.cycle.values >= START
    pred = {"base1": [d.SOH.values[k]], "base2": [base2(d.cycle.values.astype(float), d.SOH.values)[k]],
            **{m: [np.round(v[:N, 0][k], 6) for v in o[m]] for m in o}}
    y, soh, cyc, file = d.SOH_50.values[k], d.SOH.values[k], d.cycle.values[k], d.file.values[k]
    assert not any(np.isnan(v).any() for vs in pred.values() for v in vs)
    err = {m: [v - y for v in vs] for m, vs in pred.items()}

    def avg(m, q):
        return float(np.mean([rmse(e[q]) for e in err[m]]))

    # --- 3. 점수
    al, hi = np.ones(len(y), bool), soh >= 80
    rows = []
    for m in NAMES:
        one = [{"모델": NAMES[m], "시드": str(i) if len(err[m]) > 1 else "-", "RMSE_전체": rmse(e), "RMSE_80이상": rmse(e[hi]), "RMSE_80미만": rmse(e[~hi]),
                "치우침_전체": e.mean(), "치우침_80이상": e[hi].mean(), "치우침_80미만": e[~hi].mean()} for i, e in enumerate(err[m])]
        if len(one) > 1:
            t = pd.DataFrame(one).drop(columns=["모델", "시드"]).mean()
            rows.append({"모델": NAMES[m], "시드": "평균", **t})
        rows += one
    sc = pd.DataFrame(rows)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    log(f"\n[점수] %p, cycle {START} 이상 {len(y)}줄 (지금 SOH 80% 이상 {int(hi.sum())} / 미만 {int((~hi).sum())}), 치우침 = 예측 - 정답 평균")
    log(sc.round(4).to_string(index=False))
    S = {m: avg(m, al) for m in NAMES}
    win = [m for m in ("base2", "lambda0") if S["best"] < S[m]]
    verdict = {2: "성공", 1: "일부 성공", 0: "실패"}[len(win)]
    log(f"\n[판정] {verdict}: 고른 모델 {S['best']:.4f} / 기준 2 {S['base2']:.4f} ({'이김' if 'base2' in win else '못 이김'}) / λ=0 {S['lambda0']:.4f} ({'이김' if 'lambda0' in win else '못 이김'}) / 참고 기준 1 {S['base1']:.4f}")
    r0, r1 = [rmse(e) for e in err["lambda0"]], [rmse(e) for e in err["best"]]
    log(f"시드별 (λ=0 - 고른 모델): {[round(p - q, 4) for p, q in zip(r0, r1)]} / 시드 표준편차 λ=0 {np.std(r0, ddof=1):.4f}, 고른 모델 {np.std(r1, ddof=1):.4f}")

    # --- 4. 어디서 틀리나
    log("\n[구간별 RMSE] " + " / ".join(NAMES.values()) + "  (괄호는 치우침)")
    last = file[-1]
    parts = [(f"cycle {cyc[q].min()}~{cyc[q].max()}", q) for q in [(cyc > c) & (cyc <= c + 100) for c in range(0, N, 100)] if q.any()]
    parts += [(f"급히 닳기 시작({KNEE}) {cyc[q].min()}~{cyc[q].max()}", q) for q in [np.array([f.endswith(KNEE) for f in file])]]
    parts += [(f"수명 끝({last[7:]}) {cyc[q].min()}~{cyc[q].max()}", q) for q in [file == last]]
    if b == LOCKED:
        parts += [("R이 튄 구간 54~141", (cyc >= 54) & (cyc <= 141))]
    for name, q in parts:
        log(f"  {name:<34s} {int(q.sum()):4d}줄  SOH {soh[q][0]:5.1f}->{soh[q][-1]:5.1f}  " + " / ".join(f"{avg(m, q):5.2f}({np.mean([e[q].mean() for e in err[m]]):+.2f})" for m in NAMES))

    # --- 5. 입력 범위와 규칙 위반
    tr = np.vstack([pd.read_csv(f_data(t), usecols=X_COLS)[X_COLS].values for t in s["train"]])
    bad = (d[X_COLS].values[k] < tr.min(axis=0)) | (d[X_COLS].values[k] > tr.max(axis=0))
    any_bad = bad.any(axis=1)
    log(f"\n[입력 범위] 36·37번 정답 있는 줄의 최소~최대를 벗어난 줄 {int(any_bad.sum())} / {len(y)}: { {c: int(v) for c, v in zip(X_COLS, bad.sum(axis=0)) if v} }")
    for name, q in [("벗어난 줄", any_bad), ("안쪽 줄", ~any_bad)]:
        if q.any():
            log(f"  {name} {int(q.sum())}줄 (cycle {cyc[q].min()}~{cyc[q].max()})  " + " / ".join(f"{NAMES[m]} {avg(m, q):.2f}" for m in NAMES))
    log("[규칙 위반] 이웃한 두 줄 중 ε 넘게 어긴 비율(%), 용량 / 저항 (마지막 50줄 포함)")
    for m in o:
        log(f"  {NAMES[m]}: {np.mean([100 * (v[1:, 0] - v[:-1, 0] > s['eps_soh']).mean() for v in o[m]]):.2f} / {np.mean([100 * (v[:-1, 1] - v[1:, 1] > s['eps_R']).mean() for v in o[m]]):.2f}")
    ts, tr_ = ft.Qd.values / 1.1 * 100, ft.R.values
    log(f"  실제 데이터: {100 * (np.diff(ts) > s['eps_soh']).mean():.2f} / {100 * (-np.diff(tr_) > s['eps_R']).mean():.2f}")

    # --- 6. 저장
    pd.DataFrame({"cycle": cyc, "SOH": soh, "SOH_50": y, "base1": pred["base1"][0], "base2_w50": pred["base2"][0],
                  **{f"{m}_seed{i}": pred[m][i] for m in o for i in SEEDS}}).to_csv(out["pred"], index=False, encoding="utf-8")
    sc.round(6).to_csv(out["score"], index=False, encoding="utf-8-sig")
    beat = " · ".join(NAMES[m] for m in win)
    line = {"성공": f"{b}번에서 고른 모델이 기준 2와 λ=0보다 정답에 가깝다", "일부 성공": f"{b}번에서 고른 모델은 {beat}만 이겼다", "실패": f"{b}번에서 고른 모델은 기준 2와 λ=0을 이기지 못했다"}[verdict]
    draw_lines(b, cyc + AHEAD, y, pred, S, line, out["line"])
    draw_bars(b, S, {"lambda0": r0, "best": r1}, len(y), f"{verdict}: 고른 모델의 {b}번 오차는 {S['best']:.2f}%p", out["bar"])
    log("\n채점 후: " + check_hash(b))
    log(f"[끝] {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  저장: " + ", ".join(os.path.basename(p) for p in out.values()))
