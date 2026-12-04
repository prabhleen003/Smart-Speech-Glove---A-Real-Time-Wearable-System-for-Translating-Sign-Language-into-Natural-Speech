
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from config import *
from utils import csv_to_arrays


def main():
    print(f"Reading {DATA_CSV}")
    df = pd.read_csv(DATA_CSV)

    # ---- validation
    missing = [c for c in ["sample_id", "session", "label", "frame", *SENSORS] if c not in df]
    assert not missing, f"Missing columns: {missing}"
    assert df[SENSORS].notna().all().all(), "NaNs found in sensor columns"
    frames = df.groupby("sample_id").size()
    assert frames.nunique() == 1, f"Unequal frame counts: {frames.value_counts().to_dict()}"
    assert df.groupby("sample_id").label.nunique().max() == 1, "A sample has >1 label"
    print(f"{df.sample_id.nunique()} samples | {frames.iloc[0]} frames | "
          f"{df.label.nunique()} classes | sessions {sorted(df.session.unique())}")

    # ---- tensor + labels
    X, ids, labels, sessions = csv_to_arrays(df)
    le = LabelEncoder().fit(labels)
    y = le.transform(labels)

    # ---- session-based split
    tr = np.isin(sessions, TRAIN_SESSIONS)
    va = np.isin(sessions, VAL_SESSIONS)
    te = np.isin(sessions, TEST_SESSIONS)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()}")

    # ---- scaler (train only -> no leakage)
    mean = X[tr].reshape(-1, X.shape[2]).mean(0)
    std = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-8
    np.savez(ARRAY_DIR / "scaler.npz", mean=mean, std=std)

    np.savez_compressed(ARRAY_DIR / "dataset.npz", X=X, y=y, sample_id=ids,
                        session=sessions, train_idx=np.where(tr)[0],
                        val_idx=np.where(va)[0], test_idx=np.where(te)[0])
    with open(ARRAY_DIR / "labels.json", "w") as f:
        json.dump(list(le.classes_), f, indent=2)
    print("Saved artifacts to", ARRAY_DIR)


if __name__ == "__main__":
    main()
