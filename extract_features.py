
import json
import numpy as np
from config import *
from utils import load_prepared, extract_features


def main():
    d, _ = load_prepared()
    F, names = extract_features(d["X"])
    np.savez_compressed(ARRAY_DIR / "features.npz", F=F)
    with open(ARRAY_DIR / "feature_names.json", "w") as f:
        json.dump(names, f)
    print(f"Feature matrix {F.shape} saved")


if __name__ == "__main__":
    main()
