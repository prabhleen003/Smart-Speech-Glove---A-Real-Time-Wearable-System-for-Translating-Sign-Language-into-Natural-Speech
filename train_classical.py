
import argparse, json, time
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import *
from utils import load_prepared


def build_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=10, gamma="scale"), method="sigmoid", cv=3)),
        "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "extra_trees": ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
        "hgb": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "svm", "rf", "extra_trees"])
    args = ap.parse_args()

    d, classes = load_prepared()
    F = np.load(ARRAY_DIR / "features.npz")["F"]
    y = d["y"]
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]
    models = build_models()

    for name in args.models:
        t0 = time.time()
        m = models[name].fit(F[tr], y[tr])
        pv, pt = m.predict_proba(F[va]), m.predict_proba(F[te])
        np.save(PRED_DIR / f"{name}_val.npy", pv)
        np.save(PRED_DIR / f"{name}_test.npy", pt)
        joblib.dump(m, MODEL_DIR / f"{name}.joblib")
        res = {"model": name, "val_acc": accuracy_score(y[va], pv.argmax(1)),
               "val_macro_f1": f1_score(y[va], pv.argmax(1), average="macro"),
               "train_seconds": round(time.time() - t0, 1)}
        json.dump(res, open(OUT_DIR / f"train_{name}.json", "w"), indent=2)
        print(f"{name:12s} val_acc={res['val_acc']:.4f}  ({res['train_seconds']}s)")


if __name__ == "__main__":
    main()
