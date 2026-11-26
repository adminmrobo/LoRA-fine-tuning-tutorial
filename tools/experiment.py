"""EP.02 LoRA 실험 재현 — 저장소 맨 위 폴더에서 `python3 tools/experiment.py`

숫자 읽는 망(256 → 128 → 10)을 바른 숫자로 학습한 뒤, 거꾸로 뒤집은(180도) 숫자에 맞게 고친다.
  A) 전체 미세조정: 34,186개 가중치를 모두 다시 학습
  B) LoRA: 첫 층 W(128×256)는 얼려 두고, 얇은 행렬 B(128×r)·A(r×256)만 학습
데이터: scikit-learn 내장 손글씨 숫자 1,797장(8×8, UCI) → 16×16으로 키움(픽셀 하나를 2×2로).
시드 고정(7). 두 번 실행하면 같은 data/lora_run.json 이 나온다.
"""
import json
import numpy as np
from sklearn.datasets import load_digits

SEED = 7
g = np.random.default_rng(SEED)

# ---------- 데이터 ----------
d = load_digits()
img = np.kron(d.images, np.ones((2, 2))) / 16.0          # 1797 × 16 × 16, 0~1
lab = d.target
idx = g.permutation(len(lab))
tr, te = idx[:1347], idx[1347:]                           # 학습 1,347장 · 시험 450장
flip = lambda a: a[:, ::-1, ::-1]                         # 180도 뒤집기
Xn_tr, Xn_te = img[tr].reshape(-1, 256), img[te].reshape(-1, 256)
Xu_tr, Xu_te = flip(img[tr]).reshape(-1, 256), flip(img[te]).reshape(-1, 256)
y_tr, y_te = lab[tr], lab[te]

# ---------- 망 ----------
D, K = 128, 256


def forward(X, P, dW=None):
    W = P["W1"] if dW is None else P["W1"] + dW
    h = np.maximum(0, X @ W.T + P["b1"])
    return h, h @ P["W2"].T + P["b2"]


def acc(X, y, P, dW=None):
    return float((forward(X, P, dW)[1].argmax(1) == y).mean())


def grads(X, y, P, dW=None):
    """교차 엔트로피 손실의 기울기. 반환: (gW1, gb1, gW2, gb2)"""
    h, z = forward(X, P, dW)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1; p /= len(y)
    gW2 = p.T @ h; gb2 = p.sum(0)
    dh = (p @ P["W2"]) * (h > 0)
    return dh.T @ X, dh.sum(0), gW2, gb2


class Adam:
    def __init__(s, shapes, lr):
        s.lr, s.t = lr, 0
        s.m = [np.zeros(x) for x in shapes]; s.v = [np.zeros(x) for x in shapes]

    def step(s, params, gs):
        s.t += 1
        for i, (p, gr) in enumerate(zip(params, gs)):
            s.m[i] = .9 * s.m[i] + .1 * gr
            s.v[i] = .999 * s.v[i] + .001 * gr * gr
            mh = s.m[i] / (1 - .9 ** s.t); vh = s.v[i] / (1 - .999 ** s.t)
            p -= s.lr * mh / (np.sqrt(vh) + 1e-8)


def batches(n, bs=32):
    o = g.permutation(n)
    for i in range(0, n, bs):
        yield o[i:i + bs]


# ---------- 1) 바른 숫자로 기본 망 학습 ----------
P = {"W1": g.normal(0, np.sqrt(2 / K), (D, K)), "b1": np.zeros(D),
     "W2": g.normal(0, np.sqrt(2 / D), (10, D)), "b2": np.zeros(10)}
keys = ["W1", "b1", "W2", "b2"]
opt = Adam([P[k].shape for k in keys], 0.002)
for ep in range(40):
    for b in batches(len(y_tr)):
        opt.step([P[k] for k in keys], grads(Xn_tr[b], y_tr[b], P))
base = {k: v.copy() for k, v in P.items()}
n_all = sum(v.size for v in base.values())
out = {"seed": SEED, "nTrain": int(len(tr)), "nTest": int(len(te)), "nAll": int(n_all),
       "base": {"normal": acc(Xn_te, y_te, base), "upside": acc(Xu_te, y_te, base)}}
print("base", out["base"], "weights", n_all)

STEPS, EVERY, LR = 1200, 20, 0.009


def stream():
    """뒤집은 학습 숫자를 32장씩, 정해진 스텝 수만큼"""
    while True:
        for b in batches(len(y_tr)):
            yield b


# ---------- 2) 전체 미세조정 ----------
P = {k: v.copy() for k, v in base.items()}
opt = Adam([P[k].shape for k in keys], LR)
curve, it = [], stream()
for t in range(STEPS + 1):
    if t % EVERY == 0:
        curve.append([t, round(acc(Xn_te, y_te, P), 4), round(acc(Xu_te, y_te, P), 4)])
    if t == STEPS:
        break
    b = next(it)
    opt.step([P[k] for k in keys], grads(Xu_tr[b], y_tr[b], P))
full = P
dW_full = full["W1"] - base["W1"]
out["full"] = {"params": int(n_all), "normal": curve[-1][1], "upside": curve[-1][2], "curve": curve,
               "changed": round(float((np.abs(dW_full) > 1e-6).mean()), 4)}
print("full", out["full"]["normal"], out["full"]["upside"], "changed share", out["full"]["changed"])


# ---------- 3) LoRA ----------
def lora(r, keep=False):
    A = g.normal(0, .01, (r, K)); B = np.zeros((D, r))        # 영상 코드와 같은 시작: B = 0 → 처음엔 dW = 0
    opt = Adam([A.shape, B.shape], LR)
    curve, it = [], stream()
    for t in range(STEPS + 1):
        dW = B @ A
        if t % EVERY == 0:
            curve.append([t, round(acc(Xn_te, y_te, base, dW), 4), round(acc(Xu_te, y_te, base, dW), 4)])
        if t == STEPS:
            break
        b = next(it)
        gW1 = grads(Xu_tr[b], y_tr[b], base, dW)[0]               # dW에 대한 기울기 = W1 자리의 기울기
        opt.step([A, B], [B.T @ gW1, gW1 @ A.T])
    dW = B @ A
    res = {"r": r, "params": r * (D + K), "share": round(r * (D + K) / (D * K), 4),
           "on": {"normal": acc(Xn_te, y_te, base, dW), "upside": acc(Xu_te, y_te, base, dW)},
           "off": {"normal": acc(Xn_te, y_te, base), "upside": acc(Xu_te, y_te, base)}}
    if keep:
        res["curve"] = curve
        res["A"] = A.round(4).tolist(); res["B"] = B.round(4).tolist()
    return res


sweep = [lora(r, keep=r in (2, 4)) for r in (1, 2, 4, 8, 16)]
for s in sweep:
    print("lora r=%d params=%d share=%.3f on=%s off=%s" % (s["r"], s["params"], s["share"], s["on"], s["off"]))
out["lora"] = {str(s["r"]): s for s in sweep}

# ---------- 4) 장면용 작은 자료 ----------
pool = lambda M, a, b: M.reshape(M.shape[0] // a, a, M.shape[1] // b, b).mean((1, 3))
out["W1small"] = pool(base["W1"], 4, 4).round(3).tolist()                   # 32 × 64
out["dWfullSmall"] = pool(np.abs(dW_full), 4, 4).round(4).tolist()          # 32 × 64
# 시험 숫자 7·2·4·3 하나씩(바른 판), 4단계 밝기
pick = [int(np.where(y_te == c)[0][0]) for c in (7, 2, 4, 3)]
out["samples"] = [{"label": int(y_te[i]), "px": "".join(str(min(3, int(v * 4))) for v in Xn_te[i])} for i in pick]
r4 = out["lora"]["4"]
dW4 = np.array(r4["B"]) @ np.array(r4["A"])
for s, i in zip(out["samples"], pick):
    s["baseUp"] = int(forward(Xu_te[i:i + 1], base)[1].argmax())
    s["loraUp"] = int(forward(Xu_te[i:i + 1], base, dW4)[1].argmax())
    s["offNormal"] = int(forward(Xn_te[i:i + 1], base)[1].argmax())
    s["fullNormal"] = int(forward(Xn_te[i:i + 1], full)[1].argmax())
print("samples", [(s["label"], s["baseUp"], s["loraUp"], s["offNormal"], s["fullNormal"]) for s in out["samples"]])

json.dump(out, open("data/lora_run.json", "w"), separators=(",", ":"))
print("bytes", len(json.dumps(out, separators=(",", ":"))))
