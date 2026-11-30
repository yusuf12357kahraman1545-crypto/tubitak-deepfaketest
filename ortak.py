import os, glob, random, cv2, numpy as np, torch
from torch import nn
from torch.utils.data import Dataset
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KOK = os.path.join(BASE_DIR, 'islenmis')
SONUC = os.path.join(BASE_DIR, 'results')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
ETIKET = {'real': 0, 'fake': 1}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def seed_ayarla(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class YuzVeri(Dataset):
    def __init__(self, split, kalite, egitim_modu=False):
        self.egitim_modu = egitim_modu
        self.dosyalar = []
        for sinif, y in ETIKET.items():
            for f in sorted(glob.glob(os.path.join(KOK, split, kalite, sinif, '*.png'))):
                self.dosyalar.append((f, y))
        self.videolar = [os.path.basename(f).rsplit('_', 1)[0] for f, _ in self.dosyalar]
    def __len__(self):
        return len(self.dosyalar)
    def __getitem__(self, i):
        f, y = self.dosyalar[i]
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.egitim_modu and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        img = (img - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), y

def model_olustur(onegitimli):
    w = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if onegitimli else None
    m = mobilenet_v3_small(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m

def auc_hesapla(y, p):
    y = np.asarray(y); p = np.asarray(p)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    ort_sira = np.cumsum(cnt) - (cnt - 1) / 2.0
    sira = ort_sira[inv.ravel()]
    return float((sira[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

def metrikler(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tahmin = (p >= 0.5).astype(int)
    tp = int(((tahmin == 1) & (y == 1)).sum()); fp = int(((tahmin == 1) & (y == 0)).sum())
    fn = int(((tahmin == 0) & (y == 1)).sum()); tn = int(((tahmin == 0) & (y == 0)).sum())
    acc = (tp + tn) / max(len(y), 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {'n': len(y), 'acc': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': auc_hesapla(y, p)}
