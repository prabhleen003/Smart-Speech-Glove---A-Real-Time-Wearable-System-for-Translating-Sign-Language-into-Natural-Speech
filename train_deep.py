
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from config import *
from utils import load_prepared, apply_scaler



def conv_block(i, o, k=5):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())


class CNN(nn.Module):
    def __init__(self, c_in, n_cls, w=64, p=0.3):
        super().__init__()
        self.net = nn.Sequential(conv_block(c_in, w), nn.MaxPool1d(2),
                                 conv_block(w, 2 * w), nn.MaxPool1d(2),
                                 conv_block(2 * w, 4 * w))
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(4 * w, n_cls))

    def forward(self, x):                     
        return self.head(self.net(x).mean(-1))


class GRU(nn.Module):
    def __init__(self, c_in, n_cls, h=128, p=0.3):
        super().__init__()
        self.rnn = nn.GRU(c_in, h, num_layers=2, batch_first=True, bidirectional=True, dropout=p)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, n_cls))

    def forward(self, x):
        out, _ = self.rnn(x.transpose(1, 2))
        return self.head(out.mean(1))


class CNNGRU(nn.Module):
    def __init__(self, c_in, n_cls, w=64, h=96, p=0.3):
        super().__init__()
        self.cnn = nn.Sequential(conv_block(c_in, w), nn.MaxPool1d(2), conv_block(w, w))
        self.rnn = nn.GRU(w, h, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(2 * h, n_cls))

    def forward(self, x):
        out, _ = self.rnn(self.cnn(x).transpose(1, 2))
        return self.head(out.mean(1))


ARCHS = {"cnn": CNN, "gru": GRU, "cnn_gru": CNNGRU}


# ---------------------------------------------------------- augmentation ----
def augment(x):
    """x: (B, C, T) standardised. Simulates sensor noise, per-session offsets,
    gain drift and small timing shifts."""
    B, C, T = x.shape
    x = x + 0.05 * torch.randn_like(x)                          # jitter
    x = x + 0.15 * torch.randn(B, C, 1, device=x.device)        # baseline offset
    x = x * (1 + 0.10 * torch.randn(B, C, 1, device=x.device))  # gain
    shift = int(torch.randint(-6, 7, (1,)))
    return torch.roll(x, shifts=shift, dims=-1)


# ------------------------------------------------------------------ main ----
@torch.no_grad()
def predict(model, X, device, bs=256):
    model.eval()
    out = [Fn.softmax(model(X[i:i + bs].to(device)), -1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=ARCHS)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=12)
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    d, classes = load_prepared()
    X = torch.from_numpy(apply_scaler(d["X"])).permute(0, 2, 1).contiguous()  # (N, C, T)
    y = torch.from_numpy(d["y"]).long()
    tr, va, te = d["train_idx"], d["val_idx"], d["test_idx"]

    model = ARCHS[args.arch](X.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=int(np.ceil(len(tr) / args.batch)))
    loader = DataLoader(TensorDataset(X[tr], y[tr]), batch_size=args.batch, shuffle=True)

    best, best_state, bad, t0 = -1, None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); loss_sum = 0
        for xb, yb in loader:
            xb, yb = augment(xb.to(device)), yb.to(device)
            loss = Fn.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(xb)
        acc = accuracy_score(y[va], predict(model, X[va], device).argmax(1))
        print(f"epoch {ep:3d} loss={loss_sum / len(tr):.4f} val_acc={acc:.4f}")
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping"); break

    model.load_state_dict(best_state)
    name = f"deep_{args.arch}"
    pv, pt = predict(model, X[va], device), predict(model, X[te], device)
    np.save(PRED_DIR / f"{name}_val.npy", pv)
    np.save(PRED_DIR / f"{name}_test.npy", pt)
    torch.save({"state": best_state, "arch": args.arch, "n_classes": len(classes),
                "c_in": X.shape[1]}, MODEL_DIR / f"{name}.pt")
    res = {"model": name, "val_acc": float(accuracy_score(y[va], pv.argmax(1))),
           "val_macro_f1": float(f1_score(y[va], pv.argmax(1), average="macro")),
           "train_seconds": round(time.time() - t0, 1)}
    json.dump(res, open(OUT_DIR / f"train_{name}.json", "w"), indent=2)
    print(res)


if __name__ == "__main__":
    main()
