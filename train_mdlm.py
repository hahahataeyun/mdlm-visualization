"""Retrain the small Korean masked diffusion model used by the browser demo (NumPy)."""
import json
from pathlib import Path
import numpy as np

rng = np.random.default_rng(41)
slots = [
    ["아침에", "한낮에", "저녁에", "새벽에"],
    ["연주자는", "등산객은", "요리사는", "사진가는"],
    ["공연장에서", "산길에서", "주방에서", "바닷가에서"],
    ["기타를", "배낭을", "냄비를", "카메라를"],
    ["조율하고", "메고", "꺼내고", "들고"],
    ["연주를", "산행을", "요리를", "촬영을"],
    ["시작했다.", "준비했다.", "마쳤다.", "이어갔다."],
]
length = len(slots)
vocab = [word for group in slots for word in group]
size = len(vocab)
token_ids = np.array([[vocab.index(word) for word in group] for group in slots])
batch = 128
row = np.arange(batch)

def examples():
    topic = rng.integers(4, size=batch)
    clean = np.tile(topic[:, None], (1, length))
    clean[:, 0] = rng.integers(4, size=batch)
    clean[:, -1] = rng.integers(4, size=batch)
    # Photographers can visit every location. Objects can also be taken out or held.
    shared = (topic == 3) & (rng.random(batch) < .6)
    clean[shared, 2] = rng.integers(4, size=shared.sum())
    shared = rng.random(batch) < .25
    clean[shared, 4] = rng.integers(2, 4, size=shared.sum())
    clean = token_ids[np.arange(length), clean]
    # Korean time, subject and location phrases can precede one another.
    order = rng.random((batch, 3)).argsort(axis=1)
    clean[:, :3] = np.take_along_axis(clean[:, :3], order, axis=1)
    return clean

def task():
    clean = examples()
    target = rng.integers(length, size=batch)
    # Sampling one forced mask gives an unbiased per-position estimate of
    # E_t [sum_i mask_i * CE_i / (length*t)] for uniform t and mask rate t.
    mask = rng.random(clean.shape) < rng.random((batch, 1))
    mask[row, target] = True
    x = np.eye(size+1)[np.where(mask, size, clean)].reshape(batch, -1)
    return x, target, clean[row, target]

params = [rng.normal(0, .15, (length*(size+1), 48)), np.zeros(48),
          rng.normal(0, .15, (48, length*size)), np.zeros(length*size)]
m = [np.zeros_like(p) for p in params]
v = [np.zeros_like(p) for p in params]
def forward(x, target):
    hidden = np.tanh(np.einsum("ij,jk->ik", x, params[0]) + params[1])
    logits = (np.einsum("ij,jk->ik", hidden, params[2]) + params[3]).reshape(batch, length, size)[row, target]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    return hidden, probs / probs.sum(axis=1, keepdims=True)

if __name__ == "__main__":
    for step in range(1, 1601):
        x, target, y = task()
        h, prob = forward(x, target)
        prob[row, y] -= 1
        d = np.zeros((batch, length, size))
        d[row, target] = prob / batch
        d = d.reshape(batch, -1)
        dh = (np.einsum("ij,jk->ik", d, params[2].T)) * (1-h*h)
        for i, g in enumerate([np.einsum("ij,jk->ik", x.T, dh), dh.sum(axis=0), np.einsum("ij,jk->ik", h.T, d), d.sum(axis=0)]):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            params[i] -= .003*m[i]/(1-.9**step)/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    losses = []
    for _ in range(100):
        x, target, y = task()
        _, prob = forward(x, target)
        losses.extend(-np.log(prob[row, y]))
    print("Fresh synthetic masked-token CE:", np.mean(losses), "uniform baseline:", np.log(size))
    model = dict(vocab=vocab, length=length, params=[p.round(6).tolist() for p in params])
    payload = json.dumps(model, ensure_ascii=False, separators=(",", ":"))
    Path(__file__).with_name("weights.js").write_text(
        "const mdlmWeights = " + payload + ";\n", encoding="utf-8"
    )
