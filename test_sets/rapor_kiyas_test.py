"""TUBITAK 2204-A dis test kiyaslama betigi (flow_50, chatgpt_50 vs real_50).

- Tum gorsellere (gercek ve AI) birebir ayni YuNet 1.3x yuz kirpma + 224x224 INTER_AREA
  boyutlandirma + JPEG Q=95 / Q=40 islemi uygular (ai_katman_v2_egitim.py ile ayni).
- Canli sistemdeki (app.py) topluluk skoruyla birlikte tekil model skorlarini raporlar:
    ai_mv3 = 0.75 * max(p_q95, p_q40) + 0.25 * min(p_q95, p_q40)
- Mevcut sonuc CSV'lerinin ve model agirliklarinin uzerine YAZMAZ; yeni zaman damgali
  CSV uretir (opsiyonel --no-csv ile yalnizca konsola yazar).
- Not: flow_50 ve chatgpt_50 yalnizca model dondurulduktan sonra rapor olcumu icindir;
  kalite kapisi veya esik ayarinda kullanilmamalidir.
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

REPO_DIR = Path(__file__).resolve().parent.parent
TEST_ROOT = Path(__file__).resolve().parent
DEFAULT_Q95 = REPO_DIR / "models" / "mobilenetv3s_ai_q95_s44.pth"
DEFAULT_Q40 = REPO_DIR / "models" / "mobilenetv3s_ai_q40_s44.pth"
DEFAULT_YUNET = Path(r"C:\veri\face_detection_yunet_2023mar.onnx")
DEFAULT_CSV_DIR = Path(r"C:\veri\results")


def gorsel_listele(klasor: Path):
    if not klasor.exists():
        return []
    return sorted(
        p for p in klasor.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def gorsel_oku(yol: Path):
    data = np.fromfile(str(yol), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def yunet_kirp_224(img_bgr, dedektor):
    h, w = img_bgr.shape[:2]
    kirp = None
    yuz_bulundu = False
    if h != 224 or w != 224:
        dedektor.setInputSize((w, h))
        _, yuzler = dedektor.detect(img_bgr)
        if yuzler is not None and len(yuzler) > 0:
            en_iyi = max(yuzler, key=lambda x: x[-1])
            x, y, bw, bh = en_iyi[:4]
            cx, cy = x + bw / 2.0, y + bh / 2.0
            kenar = max(bw, bh) * 1.3
            x1 = int(max(0, round(cx - kenar / 2.0)))
            y1 = int(max(0, round(cy - kenar / 2.0)))
            x2 = int(min(w, round(cx + kenar / 2.0)))
            y2 = int(min(h, round(cy + kenar / 2.0)))
            if x2 > x1 + 16 and y2 > y1 + 16:
                kirp = img_bgr[y1:y2, x1:x2]
                yuz_bulundu = True
        if kirp is None:
            k = int(min(h, w) * 0.85)
            y1, x1 = (h - k) // 2, (w - k) // 2
            kirp = img_bgr[y1 : y1 + k, x1 : x1 + k]
    else:
        kirp = img_bgr
    return cv2.resize(kirp, (224, 224), interpolation=cv2.INTER_AREA), yuz_bulundu


def jpeg_sikistir(img_bgr, kalite_q: int):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(kalite_q)])
    if not ok:
        return img_bgr
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def bgr_to_tensor(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


def model_yukle(agirlik_yolu: Path, cihaz: str):
    if not agirlik_yolu.exists():
        raise FileNotFoundError(f"Model agirligi bulunamadi: {agirlik_yolu}")
    m = mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    ckpt = torch.load(str(agirlik_yolu), map_location=cihaz, weights_only=True)
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        elif "model" in ckpt:
            ckpt = ckpt["model"]
    m.load_state_dict(ckpt)
    m.to(cihaz)
    m.eval()
    return m


@torch.no_grad()
def klasor_skorla(yollar, dedektor, m_q95, m_q40, cihaz: str, batch_size: int = 32):
    t95_list, t40_list, gecerli_yollar = [], [], []
    yuz_tespit_sayisi = 0
    okunamayan = 0

    for p in yollar:
        im = gorsel_oku(p)
        if im is None:
            okunamayan += 1
            continue
        kirp, bulundu = yunet_kirp_224(im, dedektor)
        if bulundu:
            yuz_tespit_sayisi += 1
        im_q95 = jpeg_sikistir(kirp, 95)
        im_q40 = jpeg_sikistir(kirp, 40)
        t95_list.append(bgr_to_tensor(im_q95))
        t40_list.append(bgr_to_tensor(im_q40))
        gecerli_yollar.append(p)

    if not gecerli_yollar:
        return {
            "paths": [],
            "face_detected": 0,
            "unreadable": okunamayan,
            "q95_on_q95": np.array([]),
            "q40_on_q40": np.array([]),
            "ens_on_q95": np.array([]),
            "ens_on_q40": np.array([]),
        }

    def _run_batch(model, tensors):
        out = []
        for s in range(0, len(tensors), batch_size):
            xb = torch.stack(tensors[s : s + batch_size]).to(cihaz)
            probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
            out.append(probs)
        return np.concatenate(out, axis=0)

    # Tekil akis skorlari
    p95_on_q95 = _run_batch(m_q95, t95_list)
    p40_on_q95 = _run_batch(m_q40, t95_list)
    p95_on_q40 = _run_batch(m_q95, t40_list)
    p40_on_q40 = _run_batch(m_q40, t40_list)

    # app.py topluluk kurali: 0.75 * max + 0.25 * min
    ens_on_q95 = 0.75 * np.maximum(p95_on_q95, p40_on_q95) + 0.25 * np.minimum(p95_on_q95, p40_on_q95)
    ens_on_q40 = 0.75 * np.maximum(p95_on_q40, p40_on_q40) + 0.25 * np.minimum(p95_on_q40, p40_on_q40)

    return {
        "paths": gecerli_yollar,
        "face_detected": yuz_tespit_sayisi,
        "unreadable": okunamayan,
        "q95_on_q95": p95_on_q95,
        "q40_on_q40": p40_on_q40,
        "ens_on_q95": ens_on_q95,
        "ens_on_q40": ens_on_q40,
    }


def auc_hesapla(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    ort_sira = np.cumsum(cnt) - (cnt - 1) / 2.0
    sira = ort_sira[inv.ravel()]
    return float((sira[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ikili_metrikler(y_true, y_prob, esik=0.5):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    pred = (y_prob >= esik).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    n = len(y_true)
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    auc = auc_hesapla(y_true, y_prob)
    return {
        "n_real": int((y_true == 0).sum()),
        "n_ai": int((y_true == 1).sum()),
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "auc": auc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _fmt(v, yuzde=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"%{v * 100:.2f}" if yuzde else f"{v:.4f}"


def main():
    ap = argparse.ArgumentParser(description="Flow/ChatGPT vs Real dis test kiyas betigi")
    ap.add_argument("--q95-model", type=Path, default=DEFAULT_Q95)
    ap.add_argument("--q40-model", type=Path, default=DEFAULT_Q40)
    ap.add_argument("--yunet", type=Path, default=DEFAULT_YUNET)
    ap.add_argument("--flow-dir", type=Path, default=TEST_ROOT / "flow_50")
    ap.add_argument("--chatgpt-dir", type=Path, default=TEST_ROOT / "chatgpt_50")
    ap.add_argument("--real-dir", type=Path, default=TEST_ROOT / "real_50")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--csv-out", type=Path, default=None, help="Ozel cikti CSV yolu (varsayilan: zaman damgali)")
    ap.add_argument("--no-csv", action="store_true", help="CSV dosyasi yazma")
    args = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.yunet.exists():
        raise FileNotFoundError(f"YuNet modeli bulunamadi: {args.yunet}")

    print(f"Cihaz: {cihaz} | Esik: {args.threshold:.2f}")
    print(f"q95 model: {args.q95_model}")
    print(f"q40 model: {args.q40_model}")

    dedektor = cv2.FaceDetectorYN.create(str(args.yunet), "", (320, 320), 0.6, 0.3, 5000)
    m_q95 = model_yukle(args.q95_model, cihaz)
    m_q40 = model_yukle(args.q40_model, cihaz)

    gruplar = {
        "real_50": gorsel_listele(args.real_dir),
        "flow_50": gorsel_listele(args.flow_dir),
        "chatgpt_50": gorsel_listele(args.chatgpt_dir),
    }

    skorlar = {}
    for ad, yollar in gruplar.items():
        if not yollar:
            print(f"[ATLANDI] {ad}: klasorde gorsel yok ({getattr(args, ad.split('_')[0] + '_dir')})")
            skorlar[ad] = None
            continue
        s = klasor_skorla(yollar, dedektor, m_q95, m_q40, cihaz)
        skorlar[ad] = s
        print(
            f"[OK] {ad}: {len(s['paths'])} gorsel | YuNet yuz: {s['face_detected']}/{len(s['paths'])} "
            f"| okunamayan: {s['unreadable']}"
        )

    real_s = skorlar["real_50"]
    if real_s is None or len(real_s["paths"]) == 0:
        raise RuntimeError("real_50 bos — FPR, Precision ve AUC hesaplanamaz.")

    akislar = [
        ("ai_q95 (Q95)", "q95_on_q95"),
        ("ai_q40 (Q40)", "q40_on_q40"),
        ("ai_mv3 topluluk (Q95)", "ens_on_q95"),
        ("ai_mv3 topluluk (Q40)", "ens_on_q40"),
    ]

    satirlar = []
    # Her zaman real_50 FPR tabanini yazdir
    print("\n### real_50 Tekil FPR Ozeti")
    print("| Model / Akis | N (Gercek) | FP | TN | FPR | Ort. AI Skoru |")
    print("|---|---:|---:|---:|---:|---:|")
    for akis_ad, anahtar in akislar:
        pr = real_s[anahtar]
        fp = int((pr >= args.threshold).sum())
        tn = int((pr < args.threshold).sum())
        fpr = fp / len(pr)
        print(f"| {akis_ad} | {len(pr)} | {fp} | {tn} | {_fmt(fpr, True)} | {float(pr.mean()):.4f} |")

    karsilastirmalar = []
    if skorlar["flow_50"] is not None and len(skorlar["flow_50"]["paths"]) > 0:
        karsilastirmalar.append(("flow_50 vs real_50", skorlar["flow_50"]))
    if skorlar["chatgpt_50"] is not None and len(skorlar["chatgpt_50"]["paths"]) > 0:
        karsilastirmalar.append(("chatgpt_50 vs real_50", skorlar["chatgpt_50"]))
    if (
        skorlar["flow_50"] is not None
        and skorlar["chatgpt_50"] is not None
        and len(skorlar["flow_50"]["paths"]) > 0
        and len(skorlar["chatgpt_50"]["paths"]) > 0
    ):
        birlesik = {
            "paths": skorlar["flow_50"]["paths"] + skorlar["chatgpt_50"]["paths"],
            "q95_on_q95": np.concatenate([skorlar["flow_50"]["q95_on_q95"], skorlar["chatgpt_50"]["q95_on_q95"]]),
            "q40_on_q40": np.concatenate([skorlar["flow_50"]["q40_on_q40"], skorlar["chatgpt_50"]["q40_on_q40"]]),
            "ens_on_q95": np.concatenate([skorlar["flow_50"]["ens_on_q95"], skorlar["chatgpt_50"]["ens_on_q95"]]),
            "ens_on_q40": np.concatenate([skorlar["flow_50"]["ens_on_q40"], skorlar["chatgpt_50"]["ens_on_q40"]]),
        }
        karsilastirmalar.append(("flow_50+chatgpt_50 vs real_50", birlesik))

    if karsilastirmalar:
        print("\n### TUBITAK 2204-A Dis Test Kiyas Tablosu")
        print("| Test Kumesi | Model / Akis | N (Gercek/AI) | Accuracy | Precision | Recall | F1 | FPR | AUC | TP/FP/FN/TN |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for kume_ad, ai_s in karsilastirmalar:
            y_true = np.concatenate(
                [np.zeros(len(real_s["paths"]), dtype=int), np.ones(len(ai_s["paths"]), dtype=int)]
            )
            for akis_ad, anahtar in akislar:
                y_prob = np.concatenate([real_s[anahtar], ai_s[anahtar]])
                m = ikili_metrikler(y_true, y_prob, esik=args.threshold)
                print(
                    f"| {kume_ad} | {akis_ad} | {m['n_real']}/{m['n_ai']} | "
                    f"{_fmt(m['acc'], True)} | {_fmt(m['precision'], True)} | {_fmt(m['recall'], True)} | "
                    f"{_fmt(m['f1'], True)} | {_fmt(m['fpr'], True)} | {_fmt(m['auc'])} | "
                    f"{m['tp']}/{m['fp']}/{m['fn']}/{m['tn']} |"
                )
                satirlar.append(
                    {
                        "test_set": kume_ad,
                        "model_stream": akis_ad,
                        "n_real": m["n_real"],
                        "n_ai": m["n_ai"],
                        "threshold": args.threshold,
                        "accuracy": round(m["acc"], 6),
                        "precision": round(m["precision"], 6),
                        "recall": round(m["recall"], 6),
                        "f1": round(m["f1"], 6),
                        "fpr": round(m["fpr"], 6),
                        "auc": round(m["auc"], 6) if not np.isnan(m["auc"]) else "",
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "tn": m["tn"],
                    }
                )
    else:
        print("\n[BILGI] flow_50 ve chatgpt_50 bos oldugu icin ikili metrik tablosu uretilmedi.")
        # CSV istendiyse real_50 FPR satirlarini yaz
        for akis_ad, anahtar in akislar:
            pr = real_s[anahtar]
            fp = int((pr >= args.threshold).sum())
            tn = int((pr < args.threshold).sum())
            satirlar.append(
                {
                    "test_set": "real_50_only",
                    "model_stream": akis_ad,
                    "n_real": len(pr),
                    "n_ai": 0,
                    "threshold": args.threshold,
                    "accuracy": "",
                    "precision": "",
                    "recall": "",
                    "f1": "",
                    "fpr": round(fp / len(pr), 6),
                    "auc": "",
                    "tp": 0,
                    "fp": fp,
                    "fn": 0,
                    "tn": tn,
                }
            )

    if not args.no_csv:
        if args.csv_out is not None:
            csv_yol = args.csv_out
            if csv_yol.exists():
                raise FileExistsError(f"Mevcut CSV uzerine yazilmaz: {csv_yol}")
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_yol = DEFAULT_CSV_DIR / f"rapor_kiyas_{ts}.csv"
        csv_yol.parent.mkdir(parents=True, exist_ok=True)
        alanlar = [
            "test_set", "model_stream", "n_real", "n_ai", "threshold",
            "accuracy", "precision", "recall", "f1", "fpr", "auc",
            "tp", "fp", "fn", "tn",
        ]
        with open(csv_yol, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=alanlar)
            w.writeheader()
            w.writerows(satirlar)
        print(f"\nCSV kaydedildi: {csv_yol}")


if __name__ == "__main__":
    main()
