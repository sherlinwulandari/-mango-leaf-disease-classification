"""Latih MobileNetV3 dan ResNet50 pada MLD24. Jalankan di Colab GPU: python train.py --data mld24"""
import argparse, json, random, time
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, Dataset
from model import build, EVAL_TF, TRAIN_TF

class Leaves(Dataset):
    def __init__(self, df, root, classes, tf):
        self.df, self.root, self.classes, self.tf = df.reset_index(drop=True), root, classes, tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(self.root / r.file).convert("RGB")), self.classes.index(r.kelas)

@torch.no_grad()
def predict(net, dl, dev):
    net.eval()
    out = [(net(x.to(dev)).softmax(1).cpu(), y) for x, y in dl]
    return torch.cat([p for p, _ in out]).numpy(), torch.cat([y for _, y in out]).numpy()

def md(d):
    d = d.reset_index()
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in d.values]
    return "\n".join(rows)

def error_analysis(probs, y, classes, df, root, results):
    """Daftar salah prediksi, pasangan kelas yang tertukar, dan keyakinan model saat salah."""
    best = max(("mobilenet_v3", "resnet50", "ensemble"), key=lambda k: results[k]["macro_f1"])
    p = probs[best]; pred = p.argmax(1)
    t = df[df.split == "test"].reset_index(drop=True)
    t["benar"] = [classes[i] for i in y]; t["prediksi"] = [classes[i] for i in pred]; t["keyakinan"] = p.max(1).round(3)
    err = t[t.benar != t.prediksi].sort_values("keyakinan", ascending=False)
    err.to_csv("results/errors.csv", index=False)
    pairs = err.groupby(["benar", "prediksi"]).size().sort_values(ascending=False).head(10).rename("jumlah")
    pairs.to_csv("results/top_confusions.csv")
    ok = t[t.benar == t.prediksi].keyakinan
    Path("results/error_summary.md").write_text(
        f"Model terbaik: {best}\n\nSalah: {len(err)} dari {len(t)} foto uji\n\n"
        f"Rata-rata keyakinan saat benar: {ok.mean():.3f}; saat salah: {err.keyakinan.mean():.3f}\n\n"
        "Pasangan kelas paling sering tertukar:\n\n" + md(pairs.to_frame()))
    top = err.head(12)
    if len(top):
        fig, axs = plt.subplots(3, 4, figsize=(12, 9))
        for a_ in axs.ravel(): a_.axis("off")
        for a_, (_, r) in zip(axs.ravel(), top.iterrows()):
            a_.imshow(Image.open(root / r.file).convert("RGB"))
            a_.set_title(f"benar: {r.benar}\nprediksi: {r.prediksi} ({r.keyakinan:.2f})", fontsize=8)
        plt.tight_layout(); plt.savefig("results/error_examples.png", dpi=130); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder yang berisi folder MLD24")
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv("data/split_mld24.csv")
    classes = sorted(df.kelas.unique())
    root = Path(a.data)
    def loader(split, tf, shuffle=False):
        return DataLoader(Leaves(df[df.split == split], root, classes, tf), 32, shuffle=shuffle, num_workers=2)
    train, val, test = loader("train", TRAIN_TF, True), loader("val", EVAL_TF), loader("test", EVAL_TF)
    count = df[df.split == "train"].kelas.value_counts()[classes].values
    weight = torch.tensor(count.sum() / (len(classes) * count), dtype=torch.float32).to(dev)
    results, probs = {}, {}
    Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)
    for name in ("mobilenet_v3", "resnet50"):
        net = build(name, len(classes), pretrained=True).to(dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        best, wait, history, start = 0, 0, [], time.time()
        for ep in range(a.epochs):
            if ep in (0, 3):  # 3 epoch awal hanya classifier, lalu fine-tuning seluruh lapisan
                for k, p in net.named_parameters():
                    p.requires_grad = ep == 3 or k.startswith(("classifier", "fc"))
                opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3 if ep == 0 else 1e-4)
                wait = 0
            net.train()
            if ep < 3: net.eval()  # statistik BatchNorm tetap selama backbone dibekukan
            for x, y in train:
                opt.zero_grad()
                loss_fn(net(x.to(dev)), y.to(dev)).backward()
                opt.step()
            p, y = predict(net, val, dev)
            f1 = f1_score(y, p.argmax(1), average="macro")
            history.append(f1); print(name, "epoch", ep + 1, "val macro F1", round(f1, 4))
            if f1 > best:
                best, wait = f1, 0
                torch.save({"state": net.state_dict(), "classes": classes}, f"models/{name}.pt")
            else:
                wait += 1
                if wait >= 4 and ep > 3: break
        minutes = (time.time() - start) / 60
        net.load_state_dict(torch.load(f"models/{name}.pt", map_location=dev)["state"])
        # salinan ringan (fp16) untuk deploy; ResNet50 penuh >100 MB, melebihi batas file GitHub
        half = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
        torch.save({"state": half, "classes": classes}, f"models/deploy_{name}.pt")
        probs[name], y = predict(net, test, dev)
        results[name] = {"train_minutes": round(minutes, 1), "val_history": history,
                         "size_mb": round(Path(f"models/{name}.pt").stat().st_size / 1e6, 1)}
    probs["ensemble"] = (probs["mobilenet_v3"] + probs["resnet50"]) / 2
    for name, p in probs.items():
        pred = p.argmax(1)
        r = results.setdefault(name, {})
        r["accuracy"] = accuracy_score(y, pred); r["macro_f1"] = f1_score(y, pred, average="macro")
        Path(f"results/report_{name}.txt").write_text(classification_report(y, pred, target_names=classes, digits=4))
        ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=classes, xticks_rotation=90)
        plt.title(name); plt.tight_layout(); plt.savefig(f"results/cm_{name}.png", dpi=150); plt.close()
    table = pd.DataFrame(results).T[["accuracy", "macro_f1"]].astype(float)
    ax = table.plot.bar(rot=0, ylim=(0, 1)); ax.bar_label(ax.containers[0], fmt="%.3f"); ax.bar_label(ax.containers[1], fmt="%.3f")
    plt.tight_layout(); plt.savefig("results/comparison.png", dpi=150); plt.close()
    info = pd.DataFrame(results).T[["size_mb", "train_minutes"]]
    f1_class = pd.DataFrame({n: f1_score(y, p.argmax(1), average=None) for n, p in probs.items()}, index=classes)
    tabel = table.join(info).round(4)
    Path("results/comparison.md").write_text(md(tabel) + "\n\nF1 per kelas:\n\n" + md(f1_class.round(4)))
    f1_class.plot.bar(figsize=(10, 4)); plt.ylim(0, 1); plt.tight_layout(); plt.savefig("results/f1_per_class.png", dpi=150); plt.close()
    error_analysis(probs, y, classes, df, root, results)
    Path("results/metrics.json").write_text(json.dumps(results, indent=2))
    print(table.round(4))

if __name__ == "__main__": main()
