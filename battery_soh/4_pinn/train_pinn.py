# =====================================================================
#  물리 벌점을 넣은 신경망(PINN 방식): 50사이클 뒤 SOH 예측, λ 고르기까지
# =====================================================================
# 36·37번으로 학습하고 35번으로 λ를 고른다. 38번은 마지막 채점용이라 넣으면 읽기 전에 멈춘다.
# 순서 (<작업> = 조합마다 한 파일씩 두는 임시 폴더)
#   python -X utf8 train_pinn.py prep  --work <작업>                      1) 정규화 값과 ε을 구해 로그에 적고, 기울기 식을 시험한다
#   python -X utf8 train_pinn.py train --work <작업> --seeds 0            2) 25조합 학습 (시드마다 한 묶음, 셋까지 같이 돌려도 됨)
#   python -X utf8 train_pinn.py pick  --work <작업>                      3) 표를 만들고 1등이 끝값 10에 걸렸는지 본다
#      걸리면 그 축에 100을 한 번만 더한다: train --l1 100 --l2 0 0.01 0.1 1 10 100 / train --l1 0 0.01 0.1 1 10 --l2 100
#   python -X utf8 train_pinn.py save  --work <작업>                      4) 표·모델·그림을 저장한다
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"      # 작은 행렬이라 한 줄기로 도는 편이 빠르고, 결과도 늘 같다
import argparse
import datetime
import glob
import json
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOCKED = 38                                   # 마지막 채점용 배터리

# ---------------------------------------------------------------------
# 미리 정한 것 (결과를 보기 전에 고정)
# ---------------------------------------------------------------------
X_COLS = ["Qd", "Qc", "CE", "Vmean", "R", "CC", "CV", "Tdis", "dT3941", "Vrest", "Rdc", "relax"]    # 입력 12개
NOT_INPUT = {"SOH", "SOH_50", "cycle", "file", "file_cycle", "battery"}                             # 섞이면 멈춘다
AHEAD = 50                                    # 50줄 뒤를 맞힌다
START = 50                                    # 35번 채점은 cycle 50 이상 (기준 모델과 같은 줄)
SIZES = [12, 32, 32, 2]                       # 층 크기. 출력 2개 = 50줄 뒤 SOH, 50줄 뒤 R
LR, BATCH = 0.001, 64                         # 학습률, 한 번에 보는 줄 수(벌점용 이웃 쌍도 64쌍)
MAX_EPOCH, PATIENCE = 2000, 20                # 최대 반복, 35번 오차가 이만큼 연속으로 안 줄면 멈춤
LAMBDAS = [0, 0.01, 0.1, 1, 10]
SEEDS = [0, 1, 2]

assert len(X_COLS) == 12 and len(set(X_COLS)) == 12 and not set(X_COLS) & NOT_INPUT, "입력 열이 잘못됨"


# ---------------------------------------------------------------------
# 1단계. 데이터 읽기
# ---------------------------------------------------------------------
def load(b):
    if b == LOCKED:
        sys.exit(f"멈춤: {LOCKED}번은 마지막 채점용이다. 파일을 읽지 않았다.")
    f = pd.read_csv(os.path.join(ROOT, "1_features", f"CS2_{b}_features.csv"))      # 모든 줄 (마지막 50줄 포함)
    d = pd.read_csv(os.path.join(ROOT, "2_dataset", f"CS2_{b}_dataset.csv"))            # 정답 있는 줄
    n = len(d)
    assert f.file.str.startswith(f"CS2_{b}_").all() and d.file.str.startswith(f"CS2_{b}_").all()
    assert len(f) == n + AHEAD and (f[X_COLS][:n].values == d[X_COLS].values).all()
    return {"b": b, "X": f[X_COLS].values,                                                # 입력 (모든 줄)
            "Y": np.c_[d.SOH_50.values, f.R.values[AHEAD:]],                              # 정답: 50줄 아래 SOH, 50줄 아래 R
            "n": n, "cycle": d.cycle.values, "soh": d.SOH.values,                         # soh(지금)는 구간 나누기에만 쓴다
            "file": f.file.values, "soh_all": f.Qd.values / 1.1 * 100, "R_all": f.R.values}


def eps_from(train):
    """ε: 파일이 바뀌는 자리(쉰 뒤)에서 SOH가 는 폭의 중앙값, R이 준 폭의 중앙값"""
    up, down, n = [], [], 0
    for t in train:
        at = np.flatnonzero(t["file"][1:] != t["file"][:-1])
        n += len(at)
        ds, dr = (t["soh_all"][1:] - t["soh_all"][:-1])[at], (t["R_all"][1:] - t["R_all"][:-1])[at]
        up += list(ds[ds > 0])
        down += list(-dr[dr < 0])
    return float(np.median(up)), float(np.median(down)), n, up, down


def prepare(train, s):
    """정규화한 학습 자료. 이웃 쌍은 배터리 안에서만 만든다."""
    xm, xs, ym, ys = (np.array(s[k]) for k in ("x_mean", "x_std", "y_mean", "y_std"))
    X = np.vstack([(t["X"][:t["n"]] - xm) / xs for t in train])
    Y = np.vstack([(t["Y"] - ym) / ys for t in train])
    now = np.vstack([(t["X"][:-1] - xm) / xs for t in train])      # 지금 줄
    nxt = np.vstack([(t["X"][1:] - xm) / xs for t in train])       # 바로 다음 줄
    return X, Y, now, nxt


# ---------------------------------------------------------------------
# 2단계. 신경망: 12 -> 32 -> 32 -> 2, 활성화 tanh
# ---------------------------------------------------------------------
def views(p):
    """가중치를 긴 한 줄(p)로 두고, 층마다 필요한 부분을 표 모양으로 꺼내 본다"""
    out, i = [], 0
    for a, b in zip(SIZES[:-1], SIZES[1:]):
        out.append((p[i:i + a * b].reshape(a, b), p[i + a * b:i + a * b + b]))
        i += a * b + b
    return out


N_PARAM = sum(a * b + b for a, b in zip(SIZES[:-1], SIZES[1:]))


def init(seed):
    """처음 가중치: Glorot 균등분포, 편향 0. 시드에만 달려 있고 λ와는 상관없다"""
    rng, p = np.random.default_rng([seed, 0]), np.zeros(N_PARAM)
    for W, _ in views(p):
        r = np.sqrt(6 / sum(W.shape))
        W[:] = rng.uniform(-r, r, W.shape)
    return p


def forward(p, X):
    (W1, b1), (W2, b2), (W3, b3) = views(p)
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return h1, h2, h2 @ W3 + b3


# ---------------------------------------------------------------------
# 3단계. 손실 = 데이터 오차(SOH, R) + λ1 x 용량 벌점 + λ2 x 저항 벌점  (모두 정규화한 단위)
# ---------------------------------------------------------------------
def loss_grad(p, X, Y, now, nxt, l1, l2, e1, e2):
    n, m = len(X), len(now)
    A = np.vstack([X, now, nxt])                          # 세 묶음을 한 번에 예측한다
    h1, h2, o = forward(p, A)
    err = o[:n] - Y
    v1 = np.maximum(0, o[n + m:, 0] - o[n:n + m, 0] - e1)   # 다음 줄 SOH가 ε 넘게 크면 어김
    v2 = np.maximum(0, o[n:n + m, 1] - o[n + m:, 1] - e2)   # 다음 줄 R이 ε_R 넘게 작으면 어김
    loss = (err ** 2).mean(axis=0).sum() + l1 * (v1 ** 2).mean() + l2 * (v2 ** 2).mean()
    # 손실을 줄이는 방향(기울기)을 출력에서 입력 쪽으로 거꾸로 계산한다
    g = np.zeros_like(o)
    g[:n] = 2 * err / n
    g[n + m:, 0] = 2 * l1 * v1 / m
    g[n:n + m, 0] = -g[n + m:, 0]
    g[n:n + m, 1] = 2 * l2 * v2 / m
    g[n + m:, 1] = -g[n:n + m, 1]
    G = np.empty_like(p)
    (dW1, db1), (dW2, db2), (dW3, db3) = views(G)
    (_, _), (W2, _), (W3, _) = views(p)
    dW3[:], db3[:] = h2.T @ g, g.sum(axis=0)
    g = (g @ W3.T) * (1 - h2 ** 2)
    dW2[:], db2[:] = h1.T @ g, g.sum(axis=0)
    g = (g @ W2.T) * (1 - h1 ** 2)
    dW1[:], db1[:] = A.T @ g, g.sum(axis=0)
    return loss, G


def grad_check(data, e1, e2):
    """손으로 쓴 기울기 식이 '가중치를 아주 조금 움직여 잰 기울기'와 같은가 (가중치 전부)"""
    X, Y, now, nxt = data
    r, worst = np.random.default_rng(123), []
    for l1, l2 in [(0, 0), (1, 0), (0, 1), (10, 10)]:
        p = init(7) + r.normal(0, 0.3, N_PARAM)
        i, j = r.choice(len(X), BATCH, False), r.choice(len(now), BATCH, False)
        a = (X[i], Y[i], now[j], nxt[j], l1, l2, e1, e2)
        o1, o2 = forward(p, now[j])[2], forward(p, nxt[j])[2]
        hit = int((o2[:, 0] - o1[:, 0] > e1).sum()), int((o1[:, 1] - o2[:, 1] > e2).sum())
        G, N, h = loss_grad(p, *a)[1], np.empty(N_PARAM), 1e-6
        for k in range(N_PARAM):
            q = p.copy(); q[k] += h; up = loss_grad(q, *a)[0]
            q[k] -= 2 * h; N[k] = (up - loss_grad(q, *a)[0]) / (2 * h)
        rel = np.linalg.norm(G - N) / (np.linalg.norm(G) + np.linalg.norm(N))
        worst.append((l1, l2, hit, rel, np.abs(G - N).max()))
    return worst


# ---------------------------------------------------------------------
# 4단계. 학습: 예측 -> 손실 -> 가중치 고치기(Adam)를 반복. 35번 SOH 오차가 20번 연속 안 줄면 멈춘다
# ---------------------------------------------------------------------
def rmse(e):
    return float(np.sqrt((e ** 2).mean()))


def train_one(data, sel, s, seed, l1, l2):
    X, Y, now, nxt = data
    e1, e2 = s["eps_soh"] / s["y_std"][0], s["eps_R"] / s["y_std"][1]        # ε도 정규화한 단위로
    xm, xs = np.array(s["x_mean"]), np.array(s["x_std"])
    k = sel["cycle"] >= START
    Xs, ys = (sel["X"][:sel["n"]][k] - xm) / xs, sel["Y"][k, 0]
    p, m, v, t = init(seed), np.zeros(N_PARAM), np.zeros(N_PARAM), 0
    r_row, r_pair = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])     # 섞는 순서도 시드에만 달림
    best, best_p, best_ep, hist = np.inf, None, 0, []
    for ep in range(1, MAX_EPOCH + 1):
        a, c = r_row.permutation(len(X)), r_pair.permutation(len(now))
        for i in range(0, len(X), BATCH):                                    # 학습 줄을 한 바퀴 = 1에폭
            q, w = a[i:i + BATCH], c[i:i + BATCH]
            _, G = loss_grad(p, X[q], Y[q], now[w], nxt[w], l1, l2, e1, e2)
            t += 1
            m = 0.9 * m + 0.1 * G
            v = 0.999 * v + 0.001 * G * G
            p = p - LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        h = rmse(forward(p, Xs)[2][:, 0] * s["y_std"][0] + s["y_mean"][0] - ys)            # 35번 SOH RMSE(%p), 벌점은 안 넣음
        hist.append(h)
        if h < best:
            best, best_p, best_ep = h, p.copy(), ep
        elif ep - best_ep >= PATIENCE:
            break
    return best_p, best_ep, hist


# ---------------------------------------------------------------------
# 5단계. 재기 (가장 좋았던 때의 가중치로)
# ---------------------------------------------------------------------
def predict(p, X, s):
    return forward(p, (X - np.array(s["x_mean"])) / np.array(s["x_std"]))[2] * np.array(s["y_std"]) + np.array(s["y_mean"])


def violation(p, bats, s):
    """이웃한 두 줄 중 규칙을 ε 넘게 어긴 비율(%)"""
    v1, v2 = [], []
    for t in bats:
        o = predict(p, t["X"], s)
        v1.append(o[1:, 0] - o[:-1, 0] > s["eps_soh"])
        v2.append(o[:-1, 1] - o[1:, 1] > s["eps_R"])
    return 100 * float(np.concatenate(v1).mean()), 100 * float(np.concatenate(v2).mean())


def measure(p, train, sel, s):
    k = sel["cycle"] >= START
    e = predict(p, sel["X"][:sel["n"]], s) - sel["Y"]
    hi = sel["soh"] >= 80
    a, b = violation(p, train, s), violation(p, [sel], s)
    et = np.vstack([(predict(p, t["X"][:t["n"]], s) - t["Y"])[t["cycle"] >= START] for t in train])
    return {"RMSE35": rmse(e[k, 0]), "RMSE35_80이상": rmse(e[k & hi, 0]), "RMSE35_80미만": rmse(e[k & ~hi, 0]), "bias35": float(e[k, 0].mean()),
            "R_RMSE35": rmse(e[k, 1]), "용량위반_학습": a[0], "저항위반_학습": a[1], "용량위반_35": b[0], "저항위반_35": b[1],
            "RMSE_학습": rmse(et[:, 0]), "R_RMSE_학습": rmse(et[:, 1])}


# ---------------------------------------------------------------------
# 실행 순서
# ---------------------------------------------------------------------
def run_file(work, l1, l2, seed):
    return os.path.join(work, f"run_{l1:g}_{l2:g}_s{seed}.npz")


def log(text):
    print(text)
    with open(os.path.join(HERE, "train_log.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def cmd_prep(a, train, sel):
    path = os.path.join(a.work, "settings.json")
    assert not os.path.exists(path) and not os.path.exists(os.path.join(HERE, "train_log.txt")), "이미 준비함(덮어쓰지 않음)"
    os.makedirs(a.work, exist_ok=True)
    X, Y = np.vstack([t["X"][:t["n"]] for t in train]), np.vstack([t["Y"] for t in train])
    e1, e2, n, up, down = eps_from(train)
    s = {"train": [t["b"] for t in train], "select": sel["b"], "x_cols": X_COLS, "y_cols": ["SOH_50", "R_50"],
         "x_mean": X.mean(axis=0).tolist(), "x_std": X.std(axis=0).tolist(), "y_mean": Y.mean(axis=0).tolist(), "y_std": Y.std(axis=0).tolist(),
         "eps_soh": e1, "eps_R": e2}
    data = prepare(train, s)
    log(f"[준비] {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  numpy {np.__version__}, pandas {pd.__version__}")
    log(f"학습 {s['train']}번: 정답 있는 줄 {[t['n'] for t in train]} = {len(X)}줄 / 벌점용 이웃 쌍 {[len(t['X']) - 1 for t in train]} = {len(data[2])}쌍"
        f" / 고르기 {sel['b']}번: cycle {START} 이상 {int((sel['cycle'] >= START).sum())}줄")
    log(f"ε(용량)  = {e1:.4f} %p  (파일이 바뀌는 자리 {n}곳 중 SOH가 는 {len(up)}곳의 중앙값, 범위 {min(up):.3f}~{max(up):.3f})")
    log(f"ε_R(저항) = {e2:.6f} Ω  (같은 자리 중 R이 준 {len(down)}곳의 중앙값, 범위 {min(down):.5f}~{max(down):.5f})")
    log(f"정규화한 단위로 ε = {e1 / s['y_std'][0]:.4f}, ε_R = {e2 / s['y_std'][1]:.4f}  (SOH_50 평균 {s['y_mean'][0]:.3f} 표준편차 {s['y_std'][0]:.3f} / R_50 평균 {s['y_mean'][1]:.5f} 표준편차 {s['y_std'][1]:.5f})")
    log(f"가중치 {N_PARAM}개. 기울기 시험(식으로 구한 값 vs 조금 움직여 잰 값, 가중치 전부):")
    for l1, l2, hit, rel, mx in grad_check(data, e1 / s["y_std"][0], e2 / s["y_std"][1]):
        log(f"  λ1={l1:g} λ2={l2:g}  벌점에 걸린 쌍 {hit}  상대 차이 {rel:.2e}  가장 큰 차이 {mx:.2e}")
        assert rel < 1e-6, "기울기 식이 틀림"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


def cmd_train(a, train, sel, s):
    data = prepare(train, s)
    for seed in a.seeds:
        for l1 in a.l1:
            for l2 in a.l2:
                path, t0 = run_file(a.work, l1, l2, seed), datetime.datetime.now()
                assert not os.path.exists(path), f"이미 있음: {path}"
                p, ep, hist = train_one(data, sel, s, seed, l1, l2)
                r = measure(p, train, sel, s)
                np.savez(path, p=p, hist=hist, best_epoch=ep, l1=l1, l2=l2, seed=seed, sec=(datetime.datetime.now() - t0).total_seconds(), **r)
                print(f"λ1={l1:g} λ2={l2:g} 시드 {seed}: 멈춤 {len(hist)} (가장 좋을 때 {ep}) 35번 RMSE {r['RMSE35']:.3f}", flush=True)


def collect(work):
    rows = []
    for f in glob.glob(os.path.join(work, "run_*_s*.npz")):
        with np.load(f) as z:
            h = z["hist"]
            rows.append({"λ1": float(z["l1"]), "λ2": float(z["l2"]), "시드": int(z["seed"]),
                         **{k: float(z[k]) for k in z.files if k not in ("p", "hist", "l1", "l2", "seed", "best_epoch", "sec")},
                         "멈춘반복": len(h), "가장좋은반복": int(z["best_epoch"]), "RMSE35_1회째": float(h[0]), "초": float(z["sec"])})
    d = pd.DataFrame(rows).sort_values(["λ1", "λ2", "시드"]).reset_index(drop=True)
    g = d.groupby(["λ1", "λ2"])
    t = g.agg(시드수=("시드", "size"), RMSE35_평균=("RMSE35", "mean"), RMSE35_표준편차=("RMSE35", "std"), RMSE35_최소=("RMSE35", "min"), RMSE35_최대=("RMSE35", "max"),
              RMSE35_80이상=("RMSE35_80이상", "mean"), RMSE35_80미만=("RMSE35_80미만", "mean"), R_RMSE35=("R_RMSE35", "mean"),
              용량위반_학습=("용량위반_학습", "mean"), 저항위반_학습=("저항위반_학습", "mean"), 용량위반_35=("용량위반_35", "mean"), 저항위반_35=("저항위반_35", "mean"),
              가장좋은반복=("가장좋은반복", "mean")).reset_index()
    assert (t.시드수 == len(SEEDS)).all(), "시드가 모자란 조합이 있음"
    return d, t


def cmd_pick(a):
    d, t = collect(a.work)
    b = t.loc[t.RMSE35_평균.idxmin()]
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    print(t.pivot(index="λ1", columns="λ2", values="RMSE35_평균").round(3).to_string())
    print(f"1등 λ1={b.λ1:g} λ2={b.λ2:g} 평균 {b.RMSE35_평균:.3f} / 끝값 10에 걸림: λ1 {b.λ1 == 10}, λ2 {b.λ2 == 10}")


def fig_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if not f.fname.lower().endswith("malgunsl.ttf")]
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 17})
    return plt


def draw_map(t, b, base2, path):
    plt = fig_setup()
    from matplotlib.colors import LinearSegmentedColormap
    M, S = t.pivot(index="λ1", columns="λ2", values="RMSE35_평균"), t.pivot(index="λ1", columns="λ2", values="RMSE35_표준편차")
    fig, ax = plt.subplots(figsize=(12.5, 9), dpi=130)
    cm = LinearSegmentedColormap.from_list("b", ["#eef5fd", "#257de0"])
    lo, hi = np.nanmin(M.values), np.nanmax(M.values)
    ax.pcolormesh(np.arange(M.shape[1] + 1), np.arange(M.shape[0] + 1), M.values, cmap=cm, vmin=lo, vmax=hi, edgecolors="white", linewidth=4)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M.values[i, j]):
                continue
            one = M.index[i] == b.λ1 and M.columns[j] == b.λ2
            ax.text(j + .5, i + .56, f"{M.values[i, j]:.2f}", ha="center", va="center", fontsize=23, fontweight="bold" if one else "normal", color="#191919")
            ax.text(j + .5, i + .27, ("1등  " if one else "") + f"±{S.values[i, j]:.2f}", ha="center", va="center", fontsize=15, color="#191919")
            if one:
                ax.add_patch(plt.Rectangle((j + .035, i + .035), .93, .93, fill=False, ec="#191919", lw=4))
    ax.set_xticks(np.arange(M.shape[1]) + .5, [f"{v:g}" for v in M.columns])
    ax.set_yticks(np.arange(M.shape[0]) + .5, [f"{v:g}" for v in M.index])
    ax.set_xlabel("λ2 (저항 벌점의 세기)", labelpad=12)
    ax.set_ylabel("λ1 (용량 벌점의 세기)", labelpad=12)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle(f"35번 오차가 가장 작은 조합은 λ1 = {b.λ1:g}, λ2 = {b.λ2:g} ({b.RMSE35_평균:.2f}%p)", x=0.1, y=0.97, ha="left", fontsize=23, fontweight="bold")
    ax.set_title(f"칸의 숫자 = 35번 SOH 오차(RMSE, %p)의 시드 3개 평균, ± = 시드에 따른 흔들림(표준편차). 옅을수록 좋음\n견줄 값: 기준 2(최근 기울기대로) {base2:.2f}%p", loc="left", fontsize=14.5, color="#555555", pad=12)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.85, bottom=0.1)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def draw_pred(sel, y, lines, head, sub, path):
    plt = fig_setup()
    k = sel["cycle"] >= START
    x = sel["cycle"][k] + AHEAD
    fig, ax = plt.subplots(figsize=(13, 8), dpi=130)
    ax.grid(axis="y", color="#e3e3e3", lw=1)
    ax.set_axisbelow(True)
    for v, st, label in lines:
        ax.plot(x, v[k], label=label, **st)
    ax.plot(x, y[k], color="#191919", lw=2.8, label="정답: 실제 SOH")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="lower left", frameon=False, fontsize=16.5, handlelength=3.2)
    fig.suptitle(head, x=0.075, y=0.975, ha="left", fontsize=22, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=14.5, color="#555555", pad=12)
    ax.set_xlabel(f"맞히는 사이클 번호 (지금 사이클 + {AHEAD})", labelpad=10)
    ax.set_ylabel("SOH, 배터리 건강도 (%)")
    ax.set_xlim(x.min(), x.max() + 5)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, colors="#444444")
    fig.subplots_adjust(left=0.075, right=0.975, top=0.84, bottom=0.12)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def cmd_save(a, train, sel, s):
    out = {k: os.path.join(HERE, k) for k in ["lambda_scores.csv", "lambda_table.csv", "lambda_map.png", "pred_35.png", "models"]}
    for p in out.values():
        assert not os.path.exists(p), f"이미 있음(덮어쓰지 않음): {p}"
    d, t = collect(a.work)
    b = t.loc[t.RMSE35_평균.idxmin()]
    best, zero = (b.λ1, b.λ2), (0.0, 0.0)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    log(f"\n[학습 결과] {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {len(d)}번 학습, 합계 {d.초.sum():.0f}초")
    log(d.drop(columns="초").round(4).to_string(index=False))
    log("\n[시드 평균]\n" + t.round(4).to_string(index=False))
    log(f"\n[1등] λ1={best[0]:g}, λ2={best[1]:g}: 35번 RMSE 평균 {b.RMSE35_평균:.4f}")
    d.drop(columns="초").round(6).to_csv(out["lambda_scores.csv"], index=False, encoding="utf-8-sig")
    t.round(6).to_csv(out["lambda_table.csv"], index=False, encoding="utf-8-sig")

    os.makedirs(out["models"])
    P = {}
    for name, (l1, l2) in {"best": best, "lambda0": zero}.items():
        P[name] = []
        for seed in SEEDS:
            with np.load(run_file(a.work, l1, l2, seed)) as z:
                p = z["p"]
            P[name].append(p)
            w = {f"{k}{i + 1}": m for i, pair in enumerate(views(p)) for k, m in zip("Wb", pair)}
            np.savez(os.path.join(out["models"], f"{name}_seed{seed}.npz"), l1=l1, l2=l2, seed=seed, **w)
    with open(os.path.join(out["models"], "settings.json"), "w", encoding="utf-8") as f:
        json.dump({**s, "best_lambda": best, "sizes": SIZES, "activation": "tanh"}, f, ensure_ascii=False, indent=1)

    # 기준 모델과 같은 줄에서 견주기
    base = pd.read_csv(os.path.join(ROOT, "3_baseline", f"CS2_{sel['b']}_baseline.csv"))
    n, y = sel["n"], sel["Y"][:, 0]
    pred = {k: [predict(p, sel["X"][:n], s)[:, 0] for p in v] for k, v in P.items()}
    k, hi = sel["cycle"] >= START, sel["soh"] >= 80
    who = {"기준 1": [base.base1.values], "기준 2": [base.base2_w50.values], "λ=0": pred["lambda0"], "고른 모델": pred["best"]}
    sc = {m: [np.mean([rmse((v - y)[q]) for v in vs]) for q in (k, k & hi, k & ~hi)] for m, vs in who.items()}
    log(f"\n[35번에서 견주기] RMSE %p, 신경망은 시드 3개 RMSE의 평균 (전체 / 80% 이상 / 80% 미만)")
    for m, v in sc.items():
        log(f"  {m}: " + " / ".join(f"{q:.3f}" for q in v))
    log("\n[100사이클씩] RMSE %p: " + " / ".join(who))
    for lo in range(0, n, 100):
        q = k & (sel["cycle"] > lo) & (sel["cycle"] <= lo + 100)
        log(f"  cycle {sel['cycle'][q].min():4d}~{sel['cycle'][q].max():4d}  " + " / ".join(f"{np.mean([rmse((v - y)[q]) for v in vs]):6.2f}" for vs in who.values()))

    draw_map(t, b, sc["기준 2"][0], out["lambda_map.png"])
    order = sorted(sc, key=lambda m: sc[m][0])
    same = best == zero
    lines = [(base.base2_w50.values, dict(color="#8a8a8a", lw=2.2, ls=(0, (1, 1.5))), f"기준 2: 최근 기울기대로 (오차 {sc['기준 2'][0]:.2f}%p)"),
             (np.mean(pred["lambda0"], axis=0), dict(color="#5a5a5a", lw=1.8, ls=(0, (7, 2, 1.5, 2))), f"신경망, 벌점 없음 λ=0 (오차 {sc['λ=0'][0]:.2f}%p)")]
    if not same:
        lines.append((np.mean(pred["best"], axis=0), dict(color="#257de0", lw=2.6, ls=(0, (6, 1.6))), f"신경망, 고른 λ1={best[0]:g} λ2={best[1]:g} (오차 {sc['고른 모델'][0]:.2f}%p)"))
    draw_pred(sel, y, lines, f"35번: 오차가 작은 순서는 {' < '.join(dict.fromkeys(order))}",
              f"오차 = RMSE(작을수록 좋음), {int(k.sum())}줄. 신경망 선은 시드 3개 예측의 평균, 오차는 시드 3개 RMSE의 평균\n멈춤과 λ를 35번으로 정했으므로 신경망의 35번 점수는 실제 실력보다 좋게 나온다", out["pred_35.png"])
    log("\n저장: " + ", ".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "pick", "save"])
    ap.add_argument("--work", required=True, help="조합마다 한 파일씩 두는 임시 폴더")
    ap.add_argument("--train", type=int, nargs="+", default=[36, 37], help="학습 배터리")
    ap.add_argument("--select", type=int, default=35, help="λ를 고르고 멈춤을 정하는 배터리")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--l1", type=float, nargs="+", default=LAMBDAS)
    ap.add_argument("--l2", type=float, nargs="+", default=LAMBDAS)
    a = ap.parse_args()
    if LOCKED in [*a.train, a.select]:
        load(LOCKED)                          # 여기서 멈춘다 (다른 파일도 읽기 전)
    if a.cmd == "pick":
        cmd_pick(a)
        sys.exit()
    train, sel = [load(b) for b in a.train], load(a.select)
    if a.cmd == "prep":
        cmd_prep(a, train, sel)
    else:
        with open(os.path.join(a.work, "settings.json"), encoding="utf-8") as f:
            s = json.load(f)
        assert s["train"] == a.train and s["select"] == a.select and s["x_cols"] == X_COLS
        cmd_train(a, train, sel, s) if a.cmd == "train" else cmd_save(a, train, sel, s)
