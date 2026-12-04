
import json
import numpy as np
import pandas as pd
from config import SENSORS, SEQ_LEN, ARRAY_DIR



def csv_to_arrays(df: pd.DataFrame, seq_len: int = SEQ_LEN):

    df = df.sort_values(["sample_id", "frame"], kind="stable")
    ids, sequences = [], []
    for sid, g in df.groupby("sample_id", sort=True):
        seq = g[SENSORS].to_numpy(np.float32)
        if len(seq) != seq_len:
            seq = resample(seq, seq_len)
        ids.append(sid)
        sequences.append(seq)
    X = np.stack(sequences)
    first = df.groupby("sample_id", sort=True).first()
    labels = first["label"].to_numpy() if "label" in first else None
    sessions = first["session"].to_numpy() if "session" in first else None
    return X, np.asarray(ids), labels, sessions


def resample(seq: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(seq))
    new = np.linspace(0, 1, n)
    return np.stack([np.interp(new, old, seq[:, c]) for c in range(seq.shape[1])], 1).astype(np.float32)


def load_prepared():

    d = np.load(ARRAY_DIR / "dataset.npz")
    with open(ARRAY_DIR / "labels.json") as f:
        classes = json.load(f)
    return d, classes


def apply_scaler(X: np.ndarray) -> np.ndarray:

    s = np.load(ARRAY_DIR / "scaler.npz")
    return ((X - s["mean"]) / s["std"]).astype(np.float32)


# ------------------------------------------------------------- features ----
def extract_features(X: np.ndarray):

    N, T, C = X.shape
    d = np.diff(X, axis=1)
    t = np.arange(T) - (T - 1) / 2
    slope = (X * t[None, :, None]).sum(1) / (t ** 2).sum()

    blocks = {
        "mean": X.mean(1), "std": X.std(1), "min": X.min(1), "max": X.max(1),
        "range": X.max(1) - X.min(1), "first": X[:, 0], "last": X[:, -1],
        "delta": X[:, -1] - X[:, 0], "abs_vel": np.abs(d).mean(1),
        "vel_std": d.std(1), "t_argmax": X.argmax(1) / (T - 1),
        "t_argmin": X.argmin(1) / (T - 1), "slope": slope,
    }
    for i, idx in enumerate(np.array_split(np.arange(T), 4)):
        blocks[f"seg{i}_mean"] = X[:, idx].mean(1)

    feats, names = [], []
    for k, v in blocks.items():
        feats.append(v)
        names += [f"{SENSORS[c]}_{k}" for c in range(C)]


    for hand, sl in (("L", slice(0, 5)), ("R", slice(5, 10))):
        h = X[:, :, sl].mean(2)
        feats += [h.mean(1, keepdims=True), h.std(1, keepdims=True),
                  (h.max(1) - h.min(1))[:, None]]
        names += [f"{hand}_hand_mean", f"{hand}_hand_std", f"{hand}_hand_range"]
    return np.concatenate(feats, axis=1).astype(np.float32), names
