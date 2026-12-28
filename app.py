import base64
import gc
import glob
import hashlib
import html as html_lib
import importlib
import io
import json
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

import anatomi_ve_sahne as _anatomi_modul
importlib.reload(_anatomi_modul)  # sicak yeniden yayinda eski onbellekli modulun kalmasini onler
from anatomi_ve_sahne import (
    anatomi_analiz_et,
    arka_plan_yamalari_cikar,
    mediapipe_modelleri_yukle,
    tam_gorsel_analiz_et,
)
import canli_gunluk
from coklu_yontem_analiz import (
    fft_ve_ela_hesapla,
    orta_kutu_orani,
    xai_grad_haritalari,
    xai_occlusion_haritasi,
)
from ortak import MEAN, MODEL_DIR, STD, model_olustur
try:
    from hibrit_model_v2 import (
        hibrit_v2_gradcam,
        hibrit_v2_olustur,
    )
except Exception:
    hibrit_v2_gradcam = None
    hibrit_v2_olustur = None
try:
    from sahne_hibrit_model import (
        ela_haritasi_hesapla,
        fft_haritasi_hesapla,
        sahne_hibrit_olustur,
        sinyal_tensoru_hazirla,
    )
except Exception:
    ela_haritasi_hesapla = None
    fft_haritasi_hesapla = None
    sahne_hibrit_olustur = None
    sinyal_tensoru_hazirla = None

importlib.reload(canli_gunluk)
from canli_gunluk import (
    analiz_istatistiklerini_getir,
    analiz_kaydi_ekle,
    analiz_kayitlarini_sifirla,
)

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

BASE_PATH = Path(__file__).resolve().parent
BASE_DIR = str(BASE_PATH)
YUNET_YOL = str(BASE_PATH / "face_detection_yunet_2023mar.onnx")
SEED_SFX = "_s44"  # seed 44: doğrulama setinde yüksek başarım
GENEL_AI_MODEL = "Ateeqq/ai-vs-human-image-detector"
# Teshis (2026-11): gemini-4-hydrogen ucretsiz katmanda 20 istek/gun (HTTP 429), gemini-3.8-flash yogunlukta HTTP 503;
# erisilebilir flash-lite modelleri once denenir, 429/503 veren modeller 10 dk atlanir.
GEMINI_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
GEMINI_VISION_MODELS = (
    "gemini-2.5-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)
GEMINI_VISION_PREFERRED = {"gemini-2.5-flash", "gemini-3.8-flash"}
GEMINI_TIMEOUT_SN = 9.0
GEMINI_VISION_TIMEOUT_SN = 20.0
_GEMINI_ATLA: Dict[str, float] = {}
GEMINI_SON_HATA: Dict[str, str] = {}
DESTEKLENEN_GORSEL_UZANTILARI = {".jpg", ".jpeg", ".png", ".webp"}
DESTEKLENEN_VIDEO_UZANTILARI = {".mp4", ".avi", ".mov"}
MAX_DOSYA_MB = 150


def _env_yukle() -> None:
    """Proje kökündeki göreceli .env dosyasını yükler (varsa)."""
    env_yol = BASE_PATH / ".env"
    if not env_yol.is_file():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=env_yol, override=False)
    except Exception:
        pass
    if not os.getenv("GEMINI_API_KEY", "").strip():
        try:
            for satir in env_yol.read_text(encoding="utf-8-sig").splitlines():
                s = satir.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and not os.getenv(k):
                    os.environ[k] = v
        except Exception:
            pass


def _gemini_api_key_al() -> str:
    """GEMINI_API_KEY değerini sırasıyla ortam değişkenlerinden ve Streamlit Secrets'tan okur."""
    _env_yukle()
    anahtar = os.getenv("GEMINI_API_KEY", "").strip()
    if anahtar:
        return anahtar
    try:
        gizli = st.secrets.get("GEMINI_API_KEY", "")
        if gizli:
            anahtar = str(gizli).strip()
            if anahtar:
                os.environ["GEMINI_API_KEY"] = anahtar
                return anahtar
    except Exception:
        pass
    return ""


_env_yukle()

st.set_page_config(
    page_title="Deepfake & AI Çok Ölçekli XAI Analiz Sistemi | TÜBİTAK 2204-A",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- KOYU SİBER GÜVENLİK DASHBOARD CSS ---
st.markdown(
    """
    <style>
    :root {
        --bg: #070b14;
        --bg-card: #0f172a;
        --bg-panel: #131c31;
        --border: #1e293b;
        --border-strong: #334155;
        --text: #f1f5f9;
        --muted: #94a3b8;
        --cyan: #38bdf8;
        --green: #10b981;
        --red: #ef4444;
        --amber: #f59e0b;
    }

    .stApp {
        background: radial-gradient(circle at top right, #0e1b36 0%, #070b14 55%) !important;
        color: #f1f5f9 !important;
    }

    header[data-testid="stHeader"],
    [data-testid="stHeader"] {
        background: rgba(7, 11, 20, 0.86) !important;
        backdrop-filter: blur(8px);
        z-index: 999 !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1222 0%, #080d18 100%) !important;
        border-right: 1px solid #1e293b !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] span {
        color: #e2e8f0;
        overflow-wrap: anywhere !important;
        line-height: 1.42 !important;
    }

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.6rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1380px !important;
    }

    /* Hero Banner */
    .cyber-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(19, 32, 58, 0.92));
        border: 1px solid #263654;
        border-radius: 16px;
        padding: 18px 22px;
        margin-top: 6px;
        margin-bottom: 16px;
        box-shadow: 0 12px 30px rgba(2, 6, 23, 0.45);
    }
    .cyber-hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
        margin-bottom: 6px;
    }
    .cyber-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.4);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .cyber-pill-row {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .cyber-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #0b1324;
        border: 1px solid #334155;
        border-radius: 999px;
        padding: 4px 11px;
        font-size: 0.75rem;
        font-weight: 700;
        color: #cbd5e1;
    }
    .cyber-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #10b981;
        box-shadow: 0 0 8px rgba(16, 185, 129, 0.8);
    }
    .cyber-hero-title {
        font-size: clamp(1.32rem, 2.3vw, 1.82rem);
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.02em;
        margin: 4px 0 4px 0;
    }
    .cyber-hero-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        line-height: 1.48;
    }

    /* Sidebar Cards */
    .sb-card {
        background: #0f172a;
        border: 1px solid #24324c;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 12px;
        font-size: 0.83rem;
        color: #cbd5e1;
    }
    .sb-card-title {
        font-size: 0.82rem;
        font-weight: 800;
        color: #38bdf8;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 8px;
    }
    .sb-card ul {
        margin: 4px 0 0 16px;
        padding: 0;
    }
    .sb-card li {
        margin-bottom: 4px;
        font-size: 0.81rem;
    }
    .sb-warn {
        background: rgba(245, 158, 11, 0.10);
        border: 1px solid rgba(245, 158, 11, 0.36);
        border-radius: 12px;
        padding: 11px 13px;
        font-size: 0.79rem;
        color: #fde68a;
        line-height: 1.45;
        margin-bottom: 10px;
    }

    /* Verdict Banner */
    .verdict-banner {
        border-radius: 16px;
        padding: 20px 24px;
        margin: 12px 0 16px 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        flex-wrap: wrap;
        box-shadow: 0 12px 28px rgba(2, 6, 23, 0.42);
    }
    .verdict-real {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.90), rgba(16, 185, 129, 0.22));
        border: 1.5px solid #10b981;
    }
    .verdict-fake {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.92), rgba(239, 68, 68, 0.24));
        border: 1.5px solid #ef4444;
    }
    .verdict-hybrid {
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.92), rgba(245, 158, 11, 0.28));
        border: 1.5px solid #f59e0b;
    }
    .verdict-kicker {
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: rgba(248, 250, 252, 0.8);
    }
    .verdict-headline {
        font-size: clamp(1.22rem, 2.2vw, 1.62rem);
        font-weight: 900;
        color: #ffffff;
        margin: 4px 0 6px 0;
    }
    .verdict-sub {
        font-size: 0.93rem;
        color: rgba(241, 245, 249, 0.92);
        line-height: 1.45;
    }
    .verdict-stat {
        background: rgba(7, 11, 20, 0.56);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        padding: 12px 18px;
        text-align: center;
        min-width: 145px;
    }
    .verdict-stat-val {
        font-size: 1.85rem;
        font-weight: 900;
        color: #ffffff;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
    }
    .verdict-stat-lbl {
        font-size: 0.75rem;
        color: #cbd5e1;
        margin-top: 4px;
        font-weight: 700;
    }

    /* Expert Commentary Card */
    .expert-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 34, 62, 0.94));
        border: 1px solid rgba(56, 189, 248, 0.38);
        border-left: 4px solid #38bdf8;
        border-radius: 14px;
        padding: 16px 20px;
        margin-bottom: 16px;
        box-shadow: 0 10px 26px rgba(2, 6, 23, 0.38);
    }
    .expert-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 8px;
    }
    .expert-title {
        font-size: 0.98rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .expert-badges {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .pill-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 700;
    }
    .pill-gemini {
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.42);
    }
    .pill-neutral {
        background: rgba(148, 163, 184, 0.14);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.32);
    }
    .pill-fake {
        background: rgba(239, 68, 68, 0.16);
        color: #fca5a5;
        border: 1px solid rgba(239, 68, 68, 0.42);
    }
    .pill-clean {
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.42);
    }
    .pill-hybrid {
        background: rgba(245, 158, 11, 0.18);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.45);
    }
    .expert-body {
        font-size: 0.93rem;
        line-height: 1.65;
        color: #e2e8f0;
        margin: 0;
    }

    /* Dashboard Chart Cards */
    .chart-card {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 8px 22px rgba(2, 6, 23, 0.34);
        margin-bottom: 14px;
    }
    .chart-head {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 10px;
    }
    .chart-title {
        font-size: 0.94rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .chart-sub {
        font-size: 0.77rem;
        color: #94a3b8;
        margin-top: 2px;
    }
    .hbar-list {
        display: flex;
        flex-direction: column;
        gap: 11px;
        padding: 4px 0;
    }
    .hbar-row {
        display: grid;
        grid-template-columns: 152px minmax(0, 1fr) 56px;
        align-items: center;
        gap: 10px;
    }
    .hbar-label {
        font-size: 0.81rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .hbar-label small {
        display: block;
        font-size: 0.69rem;
        font-weight: 500;
        color: #94a3b8;
    }
    .hbar-track {
        position: relative;
        height: 14px;
        border-radius: 999px;
        background: #17233b;
        border: 1px solid rgba(148, 163, 184, 0.18);
        overflow: hidden;
    }
    .hbar-threshold {
        position: absolute;
        left: 50%;
        top: 0;
        bottom: 0;
        width: 1.5px;
        background: rgba(248, 250, 252, 0.45);
        z-index: 2;
    }
    .hbar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .hbar-fill.fake {
        background: linear-gradient(90deg, #dc2626, #f87171);
    }
    .hbar-fill.real {
        background: linear-gradient(90deg, #059669, #34d399);
    }
    .hbar-fill.offline {
        background: #475569;
    }
    .hbar-val {
        font-size: 0.83rem;
        font-weight: 800;
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    .hbar-foot {
        display: flex;
        justify-content: space-between;
        font-size: 0.72rem;
        color: #94a3b8;
        border-top: 1px solid #1e293b;
        padding-top: 8px;
        margin-top: 8px;
    }

    /* Streamlit Widget Polish */
    [data-testid="stMetric"] {
        background: #0f172a;
        border: 1px solid #24324c;
        border-radius: 12px;
        padding: 12px 14px;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] div {
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        word-break: break-word !important;
        line-height: 1.25 !important;
        font-size: 0.84rem !important;
        color: #94a3b8 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: clamp(1.2rem, 1.9vw, 1.7rem) !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
        color: #f8fafc !important;
    }
    [data-testid="stMetricDelta"] {
        background: rgba(30, 41, 59, 0.88) !important;
        border: 1px solid rgba(148, 163, 184, 0.25) !important;
        border-radius: 8px !important;
        padding: 3px 8px !important;
        margin-top: 4px !important;
        height: auto !important;
        max-width: 100% !important;
        display: inline-flex !important;
        align-items: center !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] > div,
    [data-testid="stMetricDelta"] * {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        overflow-wrap: break-word !important;
        word-break: normal !important;
        line-height: 1.25 !important;
        font-size: 0.72rem !important;
    }
    [data-testid="stSelectbox"] label,
    [data-testid="stSelectbox"] label p,
    [data-testid="stWidgetLabel"] p {
        color: #e2e8f0 !important;
    }
    [data-testid="stFileUploader"] section {
        background: #0f172a !important;
        border: 1.5px dashed #334155 !important;
        border-radius: 14px !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stFileUploader"] section small,
    [data-testid="stFileUploader"] section span,
    [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #cbd5e1 !important;
    }
    [data-testid="stFileUploader"] button,
    [data-testid="stBaseButton-secondary"],
    button[kind="secondary"] {
        background: #1e293b !important;
        color: #f8fafc !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
    }
    [data-testid="stFileUploader"] button:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    button[kind="secondary"]:hover {
        background: #334155 !important;
        color: #ffffff !important;
        border-color: #38bdf8 !important;
    }
    [data-testid="stExpander"] {
        background: #0f172a !important;
        border: 1px solid #24324c !important;
        border-radius: 14px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:focus {
        background: #131c31 !important;
        color: #f1f5f9 !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary svg {
        color: #f1f5f9 !important;
        fill: #f1f5f9 !important;
    }
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label p,
    [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p {
        color: #e2e8f0 !important;
    }
    code,
    .stApp code,
    [data-testid="stSidebar"] code,
    .sb-card code,
    .cyber-hero code {
        background: rgba(30, 41, 59, 0.92) !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
        border-radius: 5px !important;
        padding: 1px 6px !important;
        font-size: 0.84em !important;
        white-space: pre-wrap !important;
        word-break: break-word !important;
    }

    /* st.tabs Koyu Tema Kontrast İyileştirmesi */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 8px !important;
        border-bottom: 1px solid #334155 !important;
        padding-bottom: 4px !important;
    }
    [data-testid="stTabs"] button[role="tab"] {
        background: #0f172a !important;
        color: #cbd5e1 !important;
        border: 1px solid #24324c !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 8px 14px !important;
        font-weight: 700 !important;
    }
    [data-testid="stTabs"] button[role="tab"]:hover {
        background: #1e293b !important;
        color: #f8fafc !important;
        border-color: #38bdf8 !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: #131c31 !important;
        color: #38bdf8 !important;
        border-color: #38bdf8 !important;
    }
    [data-testid="stTabs"] button[role="tab"] p {
        color: inherit !important;
        font-weight: 700 !important;
    }
    .hiz-kutu {
        background: #131c31;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 11px 14px;
        margin: 10px 0;
        font-size: 0.86rem;
        color: #e2e8f0;
    }
    @media (max-width: 720px) {
        .hbar-row {
            grid-template-columns: 112px minmax(0, 1fr) 48px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

cihaz = "cuda" if (torch.cuda.is_available() and os.environ.get("FORCE_CPU") != "1") else "cpu"


def _bellek_temizle() -> None:
    gc.collect()
    if cihaz == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def gorsel(img, caption=None):
    st.image(img, caption=caption, width="stretch")


def tensor_yap(yuz_bgr):
    rgb = cv2.cvtColor(yuz_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (
        torch.from_numpy(np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)))
        .unsqueeze(0)
        .to(cihaz)
    )


def isi_bindirme_rgb(yuz_bgr, harita_224):
    h = harita_224.astype(np.float32)
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    isi = cv2.applyColorMap(np.uint8(255 * h), cv2.COLORMAP_JET)
    ov = cv2.addWeighted(yuz_bgr, 0.55, isi, 0.45, 0)
    cv2.rectangle(ov, (36, 36), (188, 188), (255, 255, 255), 1)
    return cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)


def _rgb_to_data_uri(img_rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _model_dosya_imzasi() -> str:
    """models/*.pth dosya boyut ve degisiklik zamanlarini ozetler; yeni agirlik push edildiginde
    @st.cache_resource aninda tazelenir."""
    parcalar: List[str] = []
    try:
        for p in sorted(glob.glob(os.path.join(MODEL_DIR, "*.pth"))):
            st_bilgi = os.stat(p)
            parcalar.append(f"{os.path.basename(p)}:{st_bilgi.st_size}:{int(st_bilgi.st_mtime)}")
    except Exception:
        pass
    return hashlib.md5("|".join(parcalar).encode("utf-8")).hexdigest()[:12]


@st.cache_resource(show_spinner=False)
def modelleri_yukle(_model_imza: str = ""):
    detector = cv2.FaceDetectorYN.create(YUNET_YOL, "", (320, 320), 0.65, 0.3, 5000)
    haar_cascade = None
    try:
        if hasattr(cv2, "CascadeClassifier"):
            xml_yol = (
                getattr(getattr(cv2, "data", None), "haarcascades", "")
                + "haarcascade_frontalface_default.xml"
            )
            if xml_yol and os.path.exists(xml_yol):
                aday = cv2.CascadeClassifier(xml_yol)
                if not aday.empty():
                    haar_cascade = aday
    except Exception:
        haar_cascade = None

    modeller = {}
    for k in ("c23", "c40", "ai_q95", "ai_q40"):
        yol = os.path.join(MODEL_DIR, f"mobilenetv3s_{k}{SEED_SFX}.pth")
        m = model_olustur(False)
        m.load_state_dict(torch.load(yol, map_location="cpu", weights_only=True))
        m = m.to(cihaz).eval()
        with torch.inference_mode():
            for _ in range(3):
                m(torch.zeros(1, 3, 224, 224, device=cihaz))
        modeller[k] = m

    sahne_hibrit = None
    if sahne_hibrit_olustur is not None:
        try:
            sh_yol = os.path.join(MODEL_DIR, "sahne_hibrit.pth")
            if os.path.isfile(sh_yol):
                sh_m = sahne_hibrit_olustur(num_classes=2, dropout=0.25)
                try:
                    sh_sd = torch.load(sh_yol, map_location="cpu", weights_only=True)
                except TypeError:
                    sh_sd = torch.load(sh_yol, map_location="cpu")
                sh_m.load_state_dict(sh_sd)
                del sh_sd
                sh_m = sh_m.to(cihaz).eval()
                with torch.inference_mode():
                    dummy_rgb = torch.zeros(1, 3, 224, 224, device=cihaz)
                    dummy_ela = torch.zeros(1, 1, 224, 224, device=cihaz)
                    for _ in range(3):
                        sh_m(dummy_rgb, x_ela=dummy_ela, return_gates=True)
                    del dummy_rgb, dummy_ela
                sahne_hibrit = sh_m
        except Exception:
            sahne_hibrit = None

    pose_lm = hand_lm = None
    try:
        pose_lm, hand_lm = mediapipe_modelleri_yukle()
    except Exception:
        pose_lm, hand_lm = None, None
    gc.collect()
    return detector, haar_cascade, modeller, sahne_hibrit, pose_lm, hand_lm


BULUT_DIS_MODEL_ETIKET = "Bulut Hafif Modu: Pasif"


def dis_ai_modeli_yukle():
    """Streamlit Community Cloud (~1 GB RAM) sınırını aşmamak için ağır HuggingFace Transformers / CLIP model yüklemesi devre dışıdır."""
    return None, BULUT_DIS_MODEL_ETIKET


@st.cache_resource(show_spinner=False)
def hibrit_v2_modelleri_getir(_model_imza: str = "") -> Dict[str, torch.nn.Module]:
    """Özgün CiftDalliHibritAgV2 (v2_c23, v2_c40) ağırlıklarını @st.cache_resource ile yükler."""
    yuklu: Dict[str, torch.nn.Module] = {}
    if hibrit_v2_olustur is None:
        return yuklu
    for anahtar, dosya_ad in (("v2_c23", "hibrit_v2_c23.pth"), ("v2_c40", "hibrit_v2_c40.pth")):
        yol = os.path.join(MODEL_DIR, dosya_ad)
        if not os.path.isfile(yol):
            continue
        try:
            hv2 = hibrit_v2_olustur(num_classes=2, dropout=0.30, mod="tam")
            try:
                sd = torch.load(yol, map_location="cpu", weights_only=True)
            except TypeError:
                sd = torch.load(yol, map_location="cpu")
            hv2.load_state_dict(sd)
            del sd
            hv2 = hv2.to(cihaz).eval()
            with torch.inference_mode():
                dummy = torch.zeros(1, 3, 224, 224, device=cihaz)
                for _ in range(3):
                    hv2(dummy, return_gates=True)
                del dummy
            yuklu[anahtar] = hv2
        except Exception:
            pass
    gc.collect()
    return yuklu


def _admin_pin_al() -> str:
    """Test geçmişi sıfırlama koruması için ADMIN_PIN değerini ortam veya st.secrets üzerinden okur."""
    pin = os.getenv("ADMIN_PIN", "").strip()
    if pin:
        return pin
    try:
        gizli = st.secrets.get("ADMIN_PIN", "")
        if gizli:
            return str(gizli).strip()
    except Exception:
        pass
    return ""


def _yerel_ortam_mi() -> bool:
    """Uygulamanın bulut (Streamlit Cloud / Linux container) değil yerel Windows masaüstünde çalıştığını denetler."""
    return os.name == "nt" and not os.path.isdir("/mount/src")


_AKTIF_MODEL_IMZA = _model_dosya_imzasi()
detector, haar_cascade, modeller, sahne_hibrit_model, pose_lm, hand_lm = modelleri_yukle(_AKTIF_MODEL_IMZA)
hibrit_v2_modeller = hibrit_v2_modelleri_getir(_AKTIF_MODEL_IMZA)
ai_pipe, dis_ai_hata = dis_ai_modeli_yukle()
gemini_hazir = bool(_gemini_api_key_al())
gc.collect()


def _guvenli_anatomi_analiz(img_bgr: np.ndarray, face_boxes=None) -> Dict[str, Any]:
    """MediaPipe veya YuNet üst-gövde/göğüs yedek analizini güvenli biçimde çalıştırır."""
    try:
        return anatomi_analiz_et(img_bgr, pose_lm, hand_lm, face_boxes=face_boxes)
    except Exception:
        return {
            "anatomi_skoru": 0.0,
            "has_anatomy": False,
            "pose_bulundu": False,
            "el_sayisi": 0,
            "manipule_bolge": "",
            "ms_anatomi": 0.0,
            "durum": "%0.0 / Tespit Yok (Pasif)",
            "detaylar": ["Anatomi katmanı bu ortamda pasif (%0 ağırlık)."],
            "cizim_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        }


YUZ_GUVEN_ESIGI = 0.65
YUZ_MIN_PX = 64
YUZ_TEKIL_ALAN_ESIGI = 0.005
YUZ_KONTRAST_MIN_STD = 18.0
YUZ_NETLIK_MIN_LAPLACIAN = 25.0
YUZ_KUCUK_ESIK_PX = 80
YUZ_PROFIL_YAW_ESIGI = 0.42
YUZ_ALAN_ORAN_ESIGI = 0.02
MAX_YUZ_SAYISI = 4


def _yuz_geometri_dogrula(
    row: np.ndarray,
    img_bgr: np.ndarray,
    marj: float = 1.3,
    boyut: int = 224,
    min_px: int = YUZ_MIN_PX,
    min_score: float = YUZ_GUVEN_ESIGI,
) -> Optional[Dict[str, Any]]:
    """YuNet tespitini (score >= min_score), minimum 64x64 boyutu, %0.5 alan oranını,
    5 nokta yüz geometrisini, 224x224 ölçek-normalize kontrastı (std >= 18) ve netliği (Laplacian >= 25) doğrular."""
    if row is None or len(row) < 15:
        return None
    h, w = img_bgr.shape[:2]
    x, y, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    re_x, re_y = float(row[4]), float(row[5])
    le_x, le_y = float(row[6]), float(row[7])
    n_x, n_y = float(row[8]), float(row[9])
    rm_x, rm_y = float(row[10]), float(row[11])
    lm_x, lm_y = float(row[12]), float(row[13])
    score = float(row[14])

    if score < min_score or min(fw, fh) < min_px:
        return None

    # Tekil yüz alanı tüm görüntü alanının %0.5'inden küçükse (cam yansıması / uzak arka plan) ele
    tekil_alan_orani = (fw * fh) / float(max(w * h, 1))
    if tekil_alan_orani < YUZ_TEKIL_ALAN_ESIGI:
        return None

    aspect = fw / max(fh, 1e-6)
    if aspect < 0.50 or aspect > 1.60:
        return None

    x_min, x_max = x - 0.15 * fw, x + 1.15 * fw
    y_min, y_max = y - 0.15 * fh, y + 1.15 * fh
    for px, py in ((re_x, re_y), (le_x, le_y), (n_x, n_y), (rm_x, rm_y), (lm_x, lm_y)):
        if not (x_min <= px <= x_max and y_min <= py <= y_max):
            return None

    eye_dx = abs(le_x - re_x)
    eye_dy = abs(le_y - re_y)
    if eye_dx < 0.18 * fw or eye_dx > 0.85 * fw:
        return None
    if eye_dy > 0.45 * fh:
        return None

    eye_mid_y = 0.5 * (re_y + le_y)
    mouth_mid_y = 0.5 * (rm_y + lm_y)
    if n_y <= eye_mid_y + 0.04 * fh:
        return None
    if mouth_mid_y <= n_y + 0.03 * fh:
        return None
    if rm_y <= eye_mid_y or lm_y <= eye_mid_y:
        return None

    eye_mid_x = 0.5 * (re_x + le_x)
    yaw_ratio = abs(n_x - eye_mid_x) / max(eye_dx, 1e-3)
    is_profile = yaw_ratio >= YUZ_PROFIL_YAW_ESIGI

    if h == boyut and w == boyut and max(fw, fh) >= boyut * 0.45:
        return {
            "bgr": img_bgr,
            "face_w": boyut,
            "face_h": boyut,
            "score": round(score, 4),
            "yaw_ratio": round(float(yaw_ratio), 3),
            "is_profile": False,
            "is_low_res": False,
            "area_px": float(boyut * boyut),
            "rank_weight": score * float(boyut),
        }

    cx, cy = x + fw / 2.0, y + fh / 2.0
    s = max(fw, fh) * marj
    x0, y0 = int(max(cx - s / 2.0, 0)), int(max(cy - s / 2.0, 0))
    x1, y1 = int(min(cx + s / 2.0, w)), int(min(cy + s / 2.0, h))
    kirpik = img_bgr[y0:y1, x0:x1]
    if kirpik.size == 0:
        return None

    # Cam yansıması / puslu hayalet yüz filtresi: yüksek çözünürlüklü telefon selfielerinde
    # Laplacian ölçek düşüşünü önlemek için 224x224 ölçek-normalize kırpıkta ölçülür.
    sonuc = cv2.resize(kirpik, (boyut, boyut), interpolation=cv2.INTER_AREA)
    gri_kirpik = cv2.cvtColor(sonuc, cv2.COLOR_BGR2GRAY)
    gri_std = float(np.std(gri_kirpik))
    lap_var = float(cv2.Laplacian(gri_kirpik, cv2.CV_64F).var())
    if gri_std < YUZ_KONTRAST_MIN_STD or lap_var < YUZ_NETLIK_MIN_LAPLACIAN:
        return None
    area_px = float(fw * fh)
    return {
        "bgr": sonuc,
        "face_w": int(round(fw)),
        "face_h": int(round(fh)),
        "score": round(score, 4),
        "yaw_ratio": round(float(yaw_ratio), 3),
        "is_profile": bool(is_profile),
        "is_low_res": bool(min(fw, fh) < YUZ_KUCUK_ESIK_PX),
        "area_px": area_px,
        "rank_weight": float(score * np.sqrt(max(area_px, 1.0))),
        "bbox": (int(max(0, x)), int(max(0, y)), int(min(w, x + fw)), int(min(h, y + fh))),
    }


def yuzleri_tespit_et_ve_sure(img_bgr, marj=1.3, boyut=224, max_faces=MAX_YUZ_SAYISI):
    """Sıkı YuNet (score >= 0.65) + 5 nokta yüz geometrisi doğrulamasıyla en iyi 4 geçerli insan yüzünü kırpar.
    Geçerli insan yüzü yoksa boş liste döndürür (nesne/manzara/desen kesinlikle kırpılmaz)."""
    t0 = time.perf_counter()
    bos_meta = {"face_count": 0, "face_area_ratio": 0.0}
    if img_bgr is None or img_bgr.size == 0:
        return [], 0.0, bos_meta
    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16:
        return [], (time.perf_counter() - t0) * 1000.0, bos_meta

    ham_tespitler = []
    max_kenar = max(w, h)
    if max_kenar > 800:
        olcek = 800.0 / float(max_kenar)
        det_w = max(16, int(round(w * olcek)))
        det_h = max(16, int(round(h * olcek)))
        det_img = cv2.resize(img_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
        sx = float(w) / float(det_w)
        sy = float(h) / float(det_h)
    else:
        det_w, det_h = w, h
        det_img = img_bgr
        sx, sy = 1.0, 1.0

    yedek_pad_kullanildi = False
    try:
        detector.setInputSize((det_w, det_h))
        _, faces = detector.detect(det_img)
        if faces is not None and len(faces) > 0:
            ham_tespitler = list(faces)
        if not ham_tespitler and det_h > det_w:
            ust_h = int(det_h * 0.65)
            if ust_h >= 40:
                detector.setInputSize((det_w, ust_h))
                _, faces_ust = detector.detect(det_img[:ust_h, :])
                if faces_ust is not None and len(faces_ust) > 0:
                    ham_tespitler = list(faces_ust)
        if not ham_tespitler:
            pad_x = max(16, int(round(det_w * 0.40)))
            pad_y = max(16, int(round(det_h * 0.40)))
            pad_img = cv2.copyMakeBorder(
                det_img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            pad_h, pad_w = pad_img.shape[:2]
            try:
                if hasattr(detector, "setScoreThreshold"):
                    detector.setScoreThreshold(0.45)
                detector.setInputSize((pad_w, pad_h))
                _, faces_pad = detector.detect(pad_img)
                if faces_pad is not None and len(faces_pad) > 0:
                    yedek_pad_kullanildi = True
                    for fp in faces_pad:
                        rp = np.array(fp, dtype=np.float32, copy=True)
                        rp[0] -= pad_x
                        rp[1] -= pad_y
                        rp[4:14:2] -= pad_x
                        rp[5:14:2] -= pad_y
                        ham_tespitler.append(rp)
            finally:
                if hasattr(detector, "setScoreThreshold"):
                    detector.setScoreThreshold(YUZ_GUVEN_ESIGI)
    except Exception:
        ham_tespitler = []

    if ham_tespitler and (sx != 1.0 or sy != 1.0):
        olcekli = []
        for row in ham_tespitler:
            r = np.array(row, dtype=np.float32, copy=True)
            r[0:14:2] *= sx
            r[1:14:2] *= sy
            olcekli.append(r)
        ham_tespitler = olcekli

    etkin_esik = 0.45 if yedek_pad_kullanildi else YUZ_GUVEN_ESIGI
    gecerli_yuzler = []
    for row in ham_tespitler:
        item = _yuz_geometri_dogrula(
            row, img_bgr, marj=marj, boyut=boyut, min_px=YUZ_MIN_PX, min_score=etkin_esik
        )
        if item is not None:
            gecerli_yuzler.append(item)

    if not gecerli_yuzler:
        return [], (time.perf_counter() - t0) * 1000.0, bos_meta

    # Baskın Ana Yüz Filtresi: Ana yüzün alanının %15'inden küçük ikincil yüzler
    # (sohbet/reklam ekran görüntüsündeki profil baloncukları, küçük köşe avatarları) elenir.
    en_buyuk_alan = max(float(y["area_px"]) for y in gecerli_yuzler)
    baskin_yuzler = [y for y in gecerli_yuzler if float(y["area_px"]) >= 0.15 * en_buyuk_alan]
    baloncuk_elenen = len(gecerli_yuzler) - len(baskin_yuzler)
    if baskin_yuzler:
        gecerli_yuzler = baskin_yuzler

    toplam_alan = sum(float(y["area_px"]) for y in gecerli_yuzler)
    face_area_ratio = min(1.0, toplam_alan / float(max(w * h, 1)))
    toplam_gecerli = len(gecerli_yuzler)

    gecerli_yuzler.sort(key=lambda d: d["rank_weight"], reverse=True)
    secilenler = gecerli_yuzler[:max_faces]
    for i, item in enumerate(secilenler):
        item["face_idx"] = i + 1

    meta = {
        "face_count": toplam_gecerli,
        "face_area_ratio": round(float(face_area_ratio), 5),
        "filtered_small_faces": baloncuk_elenen,
    }
    return secilenler, (time.perf_counter() - t0) * 1000.0, meta


def olasilik_ve_sure(model, yuz_bgr):
    """Saf çıkarım (torch.inference_mode, sadece ileri geçiş) - raporlanan ms değeri budur."""
    x = tensor_yap(yuz_bgr)
    with torch.inference_mode():
        if cihaz == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        if cihaz == "cuda":
            torch.cuda.synchronize()
        sure_ms = (time.perf_counter() - t0) * 1000.0
        olasilik = torch.softmax(out, 1)[0, 1].item()
    return olasilik, sure_ms


def hibrit_v2_olasilik_ve_kapi(model, yuz_bgr) -> Optional[Dict[str, float]]:
    """Özgün CiftDalliHibritAgV2 saf çıkarımı: sahtelik olasılığı, ms süresi, çapraz kapılar ve T sıcaklığı."""
    if model is None:
        return None
    x = logits = gates = None
    try:
        x = tensor_yap(yuz_bgr)
        with torch.inference_mode():
            if cihaz == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, gates = model(x, return_gates=True, kalibre_uygula=True)
            if cihaz == "cuda":
                torch.cuda.synchronize()
            sure_ms = (time.perf_counter() - t0) * 1000.0
            prob_fake = float(torch.softmax(logits, dim=1)[0, 1].item())
            gate_srm = float(gates[0, 0].item())
            gate_fft = float(gates[0, 1].item())
            temp_t = float(getattr(model, "sicaklik", torch.ones(1)).item())
        return {
            "prob": prob_fake,
            "ms": float(sure_ms),
            "gate_srm_rgb": gate_srm,
            "gate_fft": gate_fft,
            "temperature": temp_t,
        }
    except Exception:
        return None
    finally:
        del x, logits, gates


def sahne_hibrit_olasilik_ve_kapi(model, img_bgr) -> Optional[Dict[str, float]]:
    """Özgün SahneHibritAg çıkarımı: sahtelik olasılığı, ms süresi ve dikkat kapı ağırlıkları."""
    if model is None or sinyal_tensoru_hazirla is None:
        return None
    x_rgb = x_ela = x_fft = logits = gates = None
    try:
        x_rgb, x_ela, x_fft = sinyal_tensoru_hazirla(img_bgr, kalite=90, boyut=224, batch_ekle=True)
        x_rgb = x_rgb.to(cihaz)
        x_ela = x_ela.to(cihaz)
        x_fft = x_fft.to(cihaz)
        with torch.inference_mode():
            if cihaz == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, gates = model(x_rgb, x_ela=x_ela, x_fft=x_fft, return_gates=True)
            if cihaz == "cuda":
                torch.cuda.synchronize()
            sure_ms = (time.perf_counter() - t0) * 1000.0
            prob_fake = float(torch.softmax(logits, dim=1)[0, 1].item())
            gate_srm_rgb = float(gates[0, 0].item())
            gate_sinyal = float(gates[0, 1].item())
        return {
            "prob": prob_fake,
            "ms": float(sure_ms),
            "gate_srm_rgb": gate_srm_rgb,
            "gate_sinyal": gate_sinyal,
        }
    except Exception:
        return None
    finally:
        del x_rgb, x_ela, x_fft, logits, gates


def genel_ai_olasilik(ai_pipe_obj, img_bgr):
    """Karşılaştırma ve birleşik karar için hazır dış ViT model skoru."""
    pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    t0 = time.perf_counter()
    res = ai_pipe_obj(pil_img)
    sure_ms = (time.perf_counter() - t0) * 1000.0
    skorlar = {str(r["label"]).lower(): float(r["score"]) for r in res}
    p_ai = None
    for anahtar in ("ai", "artificial", "fake", "synthetic", "generated"):
        if anahtar in skorlar:
            p_ai = skorlar[anahtar]
            break
    if p_ai is None:
        for anahtar in ("hum", "human", "real"):
            if anahtar in skorlar:
                p_ai = 1.0 - skorlar[anahtar]
                break
    if p_ai is None:
        p_ai = 0.0
    return float(p_ai), sure_ms


@st.cache_data(show_spinner=False, max_entries=48)
def gradcam_onbellekli(yuz_bytes: bytes, model_ad: str, hedef: int = 1):
    """MobileNetV3 (features[-1]) ve CiftDalliHibritAgV2 (asama4[-1]) için önbellekli Grad-CAM."""
    yuz_bgr = np.frombuffer(yuz_bytes, dtype=np.uint8).reshape(224, 224, 3)
    hv2_map = hibrit_v2_modelleri_getir(_AKTIF_MODEL_IMZA)
    if model_ad in hv2_map and hibrit_v2_gradcam is not None:
        ov_rgb, _, _, kapi_bilgi = hibrit_v2_gradcam(hv2_map[model_ad], yuz_bgr, hedef=hedef)
        return ov_rgb, float(kapi_bilgi.get("ham_max", 0.0))

    model = modeller[model_ad]
    act, grad = [], []

    def kanca(modul, girdi, cikti):
        act.append(cikti)
        cikti.register_hook(lambda g: grad.append(g))

    h = model.features[-1].register_forward_hook(kanca)
    try:
        x = tensor_yap(yuz_bgr).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out = model(x)
        out[0, hedef].backward()
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)
    a, g = act[0].detach()[0], grad[0].detach()[0]
    cam = torch.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(dim=0)).cpu().numpy()
    ham_max = float(cam.max())
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    isi = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    sonuc_rgb = cv2.cvtColor(cv2.addWeighted(yuz_bgr, 0.55, isi, 0.45, 0), cv2.COLOR_BGR2RGB)
    del x, out, a, g, act, grad
    gc.collect()
    return sonuc_rgb, ham_max


@st.cache_data(show_spinner=False, max_entries=32)
def coklu_xai_ve_sinyal_onbellekli(kare_bytes: bytes, model_ad: str, hedef: int):
    """Grad-CAM, Grad-CAM++, Saliency, Occlusion ve 2B FFT/ELA hesaplamasını önbellekli çalıştırır."""
    t0 = time.perf_counter()
    aktif_kare = np.frombuffer(kare_bytes, dtype=np.uint8).reshape(224, 224, 3)
    hv2_map = hibrit_v2_modelleri_getir(_AKTIF_MODEL_IMZA)
    if model_ad in hv2_map:
        aktif_model = hv2_map[model_ad]
        act, grad, th_list = [], [], []

        def _k(_m, _i, out_t):
            act.append(out_t.detach())
            th_list.append(out_t.register_hook(lambda g_t: grad.append(g_t.detach())))

        h_k = aktif_model.gradcam_hedef_katman.register_forward_hook(_k)
        try:
            with torch.enable_grad():
                x_in = tensor_yap(aktif_kare).requires_grad_(True)
                aktif_model.zero_grad(set_to_none=True)
                out_l = aktif_model(x_in)
                out_l[0, hedef].backward()
            with torch.no_grad():
                a_t, g_t = act[0][0], grad[0][0]
                cam_gc = cv2.resize(
                    torch.relu((g_t.mean(dim=(1, 2), keepdim=True) * a_t).sum(dim=0)).cpu().numpy(),
                    (224, 224),
                )
                g2, g3 = g_t ** 2, g_t ** 3
                alpha = g2 / (2.0 * g2 + (a_t * g3).sum(dim=(1, 2), keepdim=True) + 1e-7)
                w_gcpp = (alpha * torch.relu(g_t)).sum(dim=(1, 2), keepdim=True)
                cam_gcpp = cv2.resize(torch.relu((w_gcpp * a_t).sum(dim=0)).cpu().numpy(), (224, 224))
                sal_raw = (
                    x_in.grad.detach()[0].abs().max(dim=0)[0].cpu().numpy()
                    if x_in.grad is not None
                    else np.zeros((224, 224), dtype=np.float32)
                )
                sal_224 = cv2.GaussianBlur(sal_raw, (15, 15), 0)
        finally:
            h_k.remove()
            for th in th_list:
                try:
                    th.remove()
                except Exception:
                    pass
            aktif_model.zero_grad(set_to_none=True)
        occ_224 = xai_occlusion_haritasi(aktif_model, aktif_kare, hedef, yama=32, adim=16)
    else:
        aktif_model = modeller[model_ad]
        cam_gc, cam_gcpp, sal_224, p_hedef, p_fake = xai_grad_haritalari(
            aktif_model, aktif_kare, hedef
        )
        occ_224 = xai_occlusion_haritasi(aktif_model, aktif_kare, hedef, yama=32, adim=16)
    (
        log_mag,
        radyal_profil,
        ela_harita,
        yf_oran,
        of_oran,
        ela_ort,
        ela_orta_oran,
        blok_orani,
    ) = fft_ve_ela_hesapla(aktif_kare)
    gc.collect()
    ms_xai = (time.perf_counter() - t0) * 1000.0
    return (
        cam_gc,
        cam_gcpp,
        sal_224,
        occ_224,
        log_mag,
        ela_harita,
        yf_oran,
        ela_ort,
        ela_orta_oran,
        ms_xai,
    )


def video_kareleri(yol: str, adet: int = 24) -> Tuple[List[Dict[str, Any]], float]:
    """Videonun başından sonuna (%0–%100) eşit aralıklı 24 kareyi tarar; her kare için
    ham + varsa kırpılmış yüz bilgisini hizalı kayıt listesi olarak döndürür."""
    cap = cv2.VideoCapture(yol)
    toplam = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    kayitlar: List[Dict[str, Any]] = []
    yunet_sureler: List[float] = []

    if toplam > 0:
        hedefler = sorted(
            set(np.linspace(0, toplam - 1, min(adet, toplam), dtype=int).tolist())
        )
        for idx in hedefler:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok and f is not None:
                yuzler, ms_y, y_meta = yuzleri_tespit_et_ve_sure(f)
                yunet_sureler.append(ms_y)
                kayitlar.append(
                    {
                        "kaynak_idx": int(idx),
                        "ham": f,
                        "yuz": yuzler[0]["bgr"] if yuzler else None,
                        "faces": yuzler,
                        "face_w": yuzler[0]["face_w"] if yuzler else 0,
                        "face_h": yuzler[0]["face_h"] if yuzler else 0,
                        "face_count": y_meta["face_count"],
                        "face_area_ratio": y_meta["face_area_ratio"],
                    }
                )

    if not kayitlar:
        cap.release()
        cap = cv2.VideoCapture(yol)
        toplam_grab = 0
        while cap.grab() and toplam_grab < 18000:
            toplam_grab += 1
        cap.release()
        if toplam_grab > 0:
            hedefler = set(
                np.linspace(0, toplam_grab - 1, min(adet, toplam_grab), dtype=int).tolist()
            )
            cap = cv2.VideoCapture(yol)
            idx = 0
            max_h = max(hedefler)
            while idx <= max_h:
                if not cap.grab():
                    break
                if idx in hedefler:
                    ok_dec, f = cap.retrieve()
                    if ok_dec and f is not None:
                        yuzler, ms_y, y_meta = yuzleri_tespit_et_ve_sure(f)
                        yunet_sureler.append(ms_y)
                        kayitlar.append(
                            {
                                "kaynak_idx": int(idx),
                                "ham": f,
                                "yuz": yuzler[0]["bgr"] if yuzler else None,
                                "faces": yuzler,
                                "face_w": yuzler[0]["face_w"] if yuzler else 0,
                                "face_h": yuzler[0]["face_h"] if yuzler else 0,
                                "face_count": y_meta["face_count"],
                                "face_area_ratio": y_meta["face_area_ratio"],
                            }
                        )
                idx += 1

    cap.release()
    return kayitlar, float(np.sum(yunet_sureler)) if yunet_sureler else 0.0


# --- VİDEO KISMİ / HİBRİT MANİPÜLASYON + GEMINI AI STUDIO CANLI SENTEZ ---
def _video_hibrit_manipulasyon_hesapla(
    frame_risks_pct: List[float], is_video: bool
) -> Dict[str, Any]:
    n = len(frame_risks_pct)
    if (not is_video) or n < 2:
        tek_r = round(float(frame_risks_pct[0]), 1) if n == 1 else 0.0
        return {
            "is_hybrid": False,
            "total_frames": n,
            "real_frames_count": int(1 if (n == 1 and tek_r < 35.0) else 0),
            "real_frames_ratio_pct": 100.0 if (n == 1 and tek_r < 35.0) else 0.0,
            "ai_peak_frames_count": int(1 if (n == 1 and tek_r >= 75.0) else 0),
            "ai_peak_frames_ratio_pct": 100.0 if (n == 1 and tek_r >= 75.0) else 0.0,
            "peak_80_count": int(1 if (n == 1 and tek_r >= 80.0) else 0),
            "min_risk_pct": tek_r,
            "avg_risk_pct": tek_r,
            "max_risk_pct": tek_r,
            "delta_risk_ort": 0.0,
            "delta_risk_maks": 0.0,
            "risk_std": 0.0,
            "peak_frames": [],
        }

    gercek_sayisi = sum(1 for r in frame_risks_pct if r < 35.0)
    zirve_75_sayisi = sum(1 for r in frame_risks_pct if r >= 75.0)
    zirve_80_sayisi = sum(1 for r in frame_risks_pct if r >= 80.0)
    gercek_oran = gercek_sayisi / float(n)
    zirve_oran = zirve_75_sayisi / float(n)
    min_r = float(min(frame_risks_pct))
    max_r = float(max(frame_risks_pct))
    ort_r = float(np.mean(frame_risks_pct))
    diffs = [abs(float(frame_risks_pct[i]) - float(frame_risks_pct[i - 1])) for i in range(1, n)]
    delta_ort = float(np.mean(diffs)) if diffs else 0.0
    delta_maks = float(max(diffs)) if diffs else 0.0
    risk_std = float(np.std(frame_risks_pct))

    sirali_zirveler = sorted(
        [{"frame": i + 1, "risk_pct": round(float(r), 1)} for i, r in enumerate(frame_risks_pct) if r >= 75.0],
        key=lambda d: d["risk_pct"],
        reverse=True,
    )[:6]

    hibrit_mi = bool(
        (gercek_oran >= 0.25)
        and ((zirve_oran >= 0.15) or (zirve_80_sayisi >= 2 and (max_r - min_r) >= 50.0))
    )
    return {
        "is_hybrid": hibrit_mi,
        "total_frames": n,
        "real_frames_count": gercek_sayisi,
        "real_frames_ratio_pct": round(gercek_oran * 100.0, 1),
        "ai_peak_frames_count": zirve_75_sayisi,
        "ai_peak_frames_ratio_pct": round(zirve_oran * 100.0, 1),
        "peak_80_count": zirve_80_sayisi,
        "min_risk_pct": round(min_r, 1),
        "avg_risk_pct": round(ort_r, 1),
        "max_risk_pct": round(max_r, 1),
        "delta_risk_ort": round(delta_ort, 1),
        "delta_risk_maks": round(delta_maks, 1),
        "risk_std": round(risk_std, 1),
        "peak_frames": sirali_zirveler,
    }


def _yerel_uzman_yorumu(ozet: Dict[str, Any]) -> str:
    risk = float(ozet["risk_score_pct"])
    sahte_mi = bool(ozet["is_fake"])
    hibrit_video = bool(ozet.get("is_hybrid_video", False))
    yuz_var = bool(ozet["has_face"])
    is_video = bool(ozet["is_video"])
    kare_sayisi = int(ozet["total_frames_scanned"])
    v_tel = ozet.get("video_telemetry") or {}

    medya_etiket = f"{kare_sayisi} eşit aralıklı video karesi" if is_video else "tekil görüntü"
    if hibrit_video:
        c1 = (
            f"İncelenen {medya_etiket} üzerinde %{risk:.1f} birleşik risk skoru (kare ortalaması %{float(v_tel.get('avg_risk_pct', 0.0)):.1f}, "
            f"zamansal sıçrama ΔRisk ort. {float(v_tel.get('delta_risk_ort', 0.0)):.1f} / maks. {float(v_tel.get('delta_risk_maks', 0.0)):.1f} puan) "
            f"hesaplanmış olup videodaki ana görseller gerçek kamera profili taşısa da (karelerin %{float(v_tel.get('real_frames_ratio_pct', 0.0)):.1f}'i <%35 riskli), "
            f"belirli karelerde (maksimum %{float(v_tel.get('max_risk_pct', risk)):.1f} risk; ≥%75 zirve oranı "
            f"%{float(v_tel.get('ai_peak_frames_ratio_pct', 0.0)):.1f}) yapay zekâ ile birleştirme, geçiş veya oynama yapıldığı görülmektedir."
        )
    elif ozet.get("is_anatomy_hybrid"):
        ana_pct_c1 = float(ozet.get("anatomy_score_pct", 0.0))
        c1 = (
            f"İncelenen {medya_etiket} üzerinde yüz ve sahne katmanları doğal kamera profiline yakın skorlar üretse de "
            f"MediaPipe üst gövde/anatomi katmanında yüksek oran ve doku anomalisi (%{ana_pct_c1:.1f}) tespit edildiğinden "
            f"adaptif bölgesel füzyon devreye alınmış ve %{risk:.1f} birleşik risk skoru ile kısmi/bölgesel yapay zekâ "
            f"manipülasyonu (inpainting veya vücut oran düzenlemesi) şüphesi belirlenmiştir."
        )
    elif sahte_mi:
        zamansal_ek = (
            f" (kareler arası sıçrama ΔRisk ort. {float(v_tel.get('delta_risk_ort', 0.0)):.1f} / maks. {float(v_tel.get('delta_risk_maks', 0.0)):.1f} puan)"
            if (is_video and v_tel)
            else ""
        )
        c1 = (
            f"Çok ölçekli adli analiz sonucunda incelenen {medya_etiket} üzerinde %{risk:.1f} birleşik risk skoru{zamansal_ek} ile "
            f"yapay zekâ üretimi veya yüz manipülasyonu (deepfake) izleri tespit edilmiştir."
        )
    else:
        zamansal_ek = (
            f" (kareler arası sıçrama ΔRisk ort. {float(v_tel.get('delta_risk_ort', 0.0)):.1f} puan)"
            if (is_video and v_tel)
            else ""
        )
        c1 = (
            f"Çok ölçekli adli analiz sonucunda incelenen {medya_etiket} üzerinde %{risk:.1f} birleşik risk skoru{zamansal_ek} hesaplanmış olup "
            f"görüntü doğal kamera kaydı profiliyle tutarlı bulunmuştur."
        )

    if yuz_var:
        c23 = float(ozet.get("c23_pct", 0.0))
        c40 = float(ozet.get("c40_pct", 0.0))
        ai95 = float(ozet.get("ai_q95_pct", 0.0))
        ai40 = float(ozet.get("ai_q40_pct", 0.0))
        baskin = (
            "1. Katman (FaceForensics++ yüz değiştirme + Özgün CiftDalliHibritAgV2)"
            if (c23 + c40) >= (ai95 + ai40)
            else "2. Katman (sıfırdan üretken AI yüz)"
        )
        if ozet["is_fake"] and not ozet.get("is_anatomy_hybrid"):
            karar_son_ek = f"olasılıkları vermiş ve kararda {baskin} sinyali belirleyici olmuştur."
            karar_son_ek_4 = f"olasılıkları üretmiş; karar ağırlığında {baskin} sinyali belirleyici olmuştur."
        else:
            karar_son_ek = "olasılıkları vermiş olup yüz katmanları düşük sahtecilik olasılığıyla doğal yüz profili göstermiştir."
            karar_son_ek_4 = "olasılıkları üretmiş olup yüz katmanları doğal yüz profili göstermiştir."
        if ozet.get("face_hybrid_v2_active"):
            v2_23 = float(ozet.get("v2_c23_pct", 0.0))
            v2_40 = float(ozet.get("v2_c40_pct", 0.0))
            v2_gsrm = float(ozet.get("v2_gate_srm_rgb_pct", 50.0))
            v2_gfft = float(ozet.get("v2_gate_fft_pct", 50.0))
            v2_t = float(ozet.get("v2_temp_avg", 1.0))
            c2 = (
                f"Özgün CiftDalliHibritAgV2 yüz uzmanımız v2_c23=%{v2_23:.1f} ve v2_c40=%{v2_40:.1f} "
                f"(SRM+RGB kapısı %{v2_gsrm:.1f}, 2B FFT kapısı %{v2_gfft:.1f}, kalibrasyon T={v2_t:.2f}) "
                f"üretirken dört MobileNetV3-Small modelimiz c23=%{c23:.1f}, c40=%{c40:.1f}, ai_q95=%{ai95:.1f}, ai_q40=%{ai40:.1f} "
                f"{karar_son_ek}"
            )
        else:
            c2 = (
                f"Dört ana MobileNetV3-Small modelimiz c23=%{c23:.1f}, c40=%{c40:.1f}, ai_q95=%{ai95:.1f} ve ai_q40=%{ai40:.1f} "
                f"{karar_son_ek_4}"
            )
    elif ozet.get("scene_hybrid_active"):
        sh_pct = float(ozet.get("scene_hybrid_pct", 0.0))
        sh_ms = float(ozet.get("scene_hybrid_ms", 0.0))
        g_srm = float(ozet.get("gate_srm_rgb_pct", 50.0))
        g_sig = float(ozet.get("gate_signal_pct", 50.0))
        c2 = (
            f"Karede doğrulanabilir ön plan yüzü bulunmadığından yüz modelleri karar dışı bırakılmış; karar doğrudan "
            f"özgün SahneHibritAg (Yüzsüz Arka Plan Modeli) çıktısı (%{sh_pct:.1f}, {sh_ms:.1f} ms) ve öğrenilen "
            f"dikkat kapı ağırlıkları (SRM+RGB: %{g_srm:.1f}, 2B FFT+ELA: %{g_sig:.1f}) üzerinden hesaplanmıştır."
        )
    else:
        c2 = (
            f"Karede doğrulanabilir yakın yüz bölgesi saptanamadığından değerlendirme tam sahne katmanına aktarılmış ve "
            f"sahne skoru %{float(ozet.get('scene_score_pct', 0.0)):.1f} olarak ölçülmüştür."
        )

    ana_var = bool(ozet.get("anatomy_detected", False))
    ana_pct = float(ozet.get("anatomy_score_pct", 0.0))
    ana_not = (
        (
            f"MediaPipe insan vücudu/üst gövde tespit ettiğinden yüksek anatomik oran/doku anomalisi (%{ana_pct:.1f}) saptanarak denkleme dahil edilmiştir."
            if ana_pct >= 50.0
            else f"MediaPipe insan vücudu/üst gövde tespit ettiğinden anatomik anomali skoru (%{ana_pct:.1f}) denkleme dahil edilmiştir."
        )
        if ana_var
        else "MediaPipe geçerli (≥0.50) insan gövdesi veya eli tespit etmediğinden anatomi katmanı pasif (%0 ağırlık) tutulmuştur."
    )
    c3 = (
        f"Sinyal katmanında 2B FFT yüksek frekans enerjisi %{float(ozet.get('fft_hf_pct', 0.0)):.1f} ve "
        f"ELA ortalama farkı {float(ozet.get('ela_mean', 0.0)):.2f} olarak ölçülmüş; {ana_not}"
    )

    if ozet.get("external_vit_active"):
        c4 = (
            f"Dış referans ViT modeli (%{float(ozet.get('external_vit_pct', 0.0)):.1f}) çapraz doğrulama amacıyla "
            f"birleşik skora dahil edilmiş olup elde edilen bulgular bilimsel karar destek çıktısı niteliğindedir."
        )
    else:
        c4 = (
            "Dış referans ViT katmanı çevrimdışı olduğundan karar yalnızca yerel model ağırlıklarıyla üretilmiş; "
            "sonuçların kesin hukuki hüküm değil bilimsel karar destek göstergesi olarak değerlendirilmesi önerilmiştir."
        )

    return f"{c1} {c2} {c3} {c4}"


def _telemetri_json_olustur(ozet: Dict[str, Any]) -> Dict[str, Any]:
    yuz_var = bool(ozet["has_face"])
    ana_var = bool(ozet.get("anatomy_detected", False))
    hibrit_video = bool(ozet.get("is_hybrid_video", False))
    if hibrit_video:
        karar_etiket = "KISMİ / HİBRİT MANİPÜLASYON TESPİT EDİLDİ"
    elif ozet["is_fake"]:
        karar_etiket = "YAPAY ZEKÂ / DEEPFAKE ŞÜPHESİ"
    else:
        karar_etiket = "DOĞAL KAMERA KAYDI (GERÇEK)"

    telemetri: Dict[str, Any] = {
        "medya_turu": "video" if ozet["is_video"] else "fotograf",
        "has_face": yuz_var,
        "has_anatomy": ana_var,
        "birlesik_risk_pct": ozet["risk_score_pct"],
        "hibrit_video_bayragi": hibrit_video,
        "nihai_karar": karar_etiket,
        "aktif_model_skorlari": {
            "CiftDalliHibritAgV2": (
                {
                    "aktif": True,
                    "v2_c23_pct": ozet.get("v2_c23_pct"),
                    "v2_c40_pct": ozet.get("v2_c40_pct"),
                    "gate_srm_rgb_pct": ozet.get("v2_gate_srm_rgb_pct"),
                    "gate_fft_pct": ozet.get("v2_gate_fft_pct"),
                    "kalibrasyon_sicaklik_T": ozet.get("v2_temp_avg"),
                }
                if (yuz_var and ozet.get("face_hybrid_v2_active"))
                else {"aktif": False, "neden": "Yüz tespit edilmedi" if not yuz_var else "Devre dışı"}
            ),
            "SahneHibritAg": (
                {
                    "aktif": True,
                    "skor_pct": ozet.get("scene_hybrid_pct"),
                    "gate_srm_rgb_pct": ozet.get("gate_srm_rgb_pct"),
                    "gate_fft_ela_pct": ozet.get("gate_signal_pct"),
                }
                if ozet.get("scene_hybrid_active")
                else {"aktif": False}
            ),
            "MobileNetV3_Yuz_Modelleri": (
                {
                    "c23_pct": ozet.get("c23_pct"),
                    "c40_pct": ozet.get("c40_pct"),
                    "ai_q95_pct": ozet.get("ai_q95_pct"),
                    "ai_q40_pct": ozet.get("ai_q40_pct"),
                }
                if yuz_var
                else "Pasif (Yüz Yok)"
            ),
            "Dis_Referans_ViT": (
                {"aktif": True, "skor_pct": ozet.get("external_vit_pct")}
                if ozet.get("external_vit_active")
                else {"aktif": False, "mod": BULUT_DIS_MODEL_ETIKET}
            ),
            "Gemini_Gorsel_Adli": (
                {
                    "aktif": True,
                    "skor_pct": ozet.get("gemini_visual_pct"),
                    "bulgular": ozet.get("gemini_visual_findings") or [],
                }
                if ozet.get("gemini_visual_active")
                else {"aktif": False}
            ),
            "Sinyal_ve_Anatomi": {
                "tam_sahne_pct": ozet.get("scene_score_pct"),
                "fft_yuksek_frekans_pct": ozet.get("fft_hf_pct"),
                "ela_ortalama": ozet.get("ela_mean"),
                "anatomi_durumu": "Aktif" if ana_var else "%0.0 / Tespit Yok (Pasif)",
                "anatomi_skor_pct": ozet.get("anatomy_score_pct") if ana_var else 0.0,
            },
        },
    }
    if ozet["is_video"] and ozet.get("video_telemetry"):
        vt = ozet["video_telemetry"]
        telemetri["video_telemetrisi"] = {
            "taranan_kare_sayisi": vt.get("total_frames"),
            "gercek_kare_orani_pct_alt35": vt.get("real_frames_ratio_pct"),
            "ai_zirve_kare_orani_pct_ust75": vt.get("ai_peak_frames_ratio_pct"),
            "min_risk_pct": vt.get("min_risk_pct"),
            "kare_ortalamasi_risk_pct": vt.get("avg_risk_pct"),
            "maks_risk_pct": vt.get("max_risk_pct"),
            "delta_risk_ort_puan": vt.get("delta_risk_ort"),
            "delta_risk_maks_puan": vt.get("delta_risk_maks"),
            "zirve_kareler": vt.get("peak_frames"),
        }
    return telemetri


def gemini_uzman_yorumu_uret(ozet: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    api_key = _gemini_api_key_al()
    yerel_metin = _yerel_uzman_yorumu(ozet)

    if not api_key:
        return {
            "source": "local_fallback",
            "source_badge": "Yerel Akademik Sentez",
            "model": "Yerel Akademik Sentez",
            "text": yerel_metin,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    sistem_talimati = (
        "Sen TÜBİTAK 2204-A Araştırma Projeleri Yarışması için geliştirilmiş Deepfake ve Yapay Zekâ "
        "Görüntü/Video Adli Analiz sisteminin bilimsel uzman değerlendiricisisin. "
        "Yalnızca sana verilen JSON telemetri verilerindeki sayısal bulgulara dayanarak tam 3-4 cümlelik, "
        "net, bilimsel ve anlaşılır Türkçe bir TÜBİTAK adli uzman yorumu üret. "
        "Eğer JSON içinde hibrit_video_bayragi true ise (videoda hem düşük riskli gerçek kareler hem de "
        "yüksek riskli AI zirve kareleri bulunuyorsa), yorumunda mutlaka açıkça 'Videodaki ana görseller gerçek "
        "kamera profili taşısa da belirli karelerde yapay zekâ ile birleştirme, geçiş veya oynama yapıldığı "
        "görülmektedir' vurgusunu gerçek ve zirve kare yüzdeleriyle birlikte yap. "
        "has_anatomy false ise anatomi katmanının pasif (%0 ağırlık) tutulduğunu belirt. "
        "birlesik_risk_pct değerini yalnızca 'birleşik risk', video_telemetrisi.kare_ortalamasi_risk_pct değerini yalnızca 'kare ortalaması' olarak adlandır; birleşik riske asla 'ortalama risk' deme ve iki değeri karıştırma. "
        "Madde işareti, başlık, emoji veya markdown kullanma; yalnızca tek bir düz Türkçe paragraf döndür."
    )
    telemetri_str = json.dumps(_telemetri_json_olustur(ozet), ensure_ascii=False, indent=2)
    kullanici_istemi = (
        f"Aşağıdaki ham adli analiz telemetrisi JSON verisini sentezleyerek 3-4 cümlelik Türkçe uzman yorumu üret:\n"
        f"{telemetri_str}"
    )

    sonuc_kutu: Dict[str, str] = {"text": "", "model": ""}
    aday_modeller = [m for m in GEMINI_VISION_MODELS if _GEMINI_ATLA.get(m, 0.0) <= time.time()]
    if not aday_modeller:
        aday_modeller = list(GEMINI_VISION_MODELS)

    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        def _yorum_tek(model_adi: str) -> Tuple[str, str]:
            try:
                cfg_kw: Dict[str, Any] = {
                    "system_instruction": sistem_talimati,
                    "temperature": 0.2,
                    "max_output_tokens": 420,
                }
                try:
                    cfg_kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                    gcfg = types.GenerateContentConfig(**cfg_kw)
                except Exception:
                    cfg_kw.pop("thinking_config", None)
                    gcfg = types.GenerateContentConfig(**cfg_kw)
                try:
                    resp = client.models.generate_content(
                        model=model_adi,
                        contents=kullanici_istemi,
                        config=gcfg,
                    )
                except Exception as first_err:
                    if "thinking" in str(first_err).lower() and "thinking_config" in cfg_kw:
                        cfg_kw.pop("thinking_config", None)
                        resp = client.models.generate_content(
                            model=model_adi,
                            contents=kullanici_istemi,
                            config=types.GenerateContentConfig(**cfg_kw),
                        )
                    else:
                        raise
                cikti = (getattr(resp, "text", None) or "").strip()
                return model_adi, cikti
            except Exception as hata:
                mesaj = str(hata).replace(api_key, "***")
                GEMINI_SON_HATA[model_adi] = mesaj[:200]
                if any(k in mesaj for k in ("429", "503", "too_many_requests", "service_unavailable", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    _GEMINI_ATLA[model_adi] = time.time() + 600.0
                return model_adi, ""

        executor = ThreadPoolExecutor(max_workers=len(aday_modeller))
        try:
            futs = [executor.submit(_yorum_tek, m) for m in aday_modeller]
            for fut in as_completed(futs, timeout=5.0):
                try:
                    m_adi, cikti = fut.result()
                except Exception:
                    continue
                if cikti:
                    sonuc_kutu["text"] = cikti
                    sonuc_kutu["model"] = m_adi
                    break
        except FuturesTimeoutError:
            pass
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass

    if sonuc_kutu["text"]:
        return {
            "source": "gemini",
            "source_badge": "Gemini AI Studio — Canlı Analiz",
            "model": sonuc_kutu["model"],
            "text": sonuc_kutu["text"],
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    return {
        "source": "local_fallback",
        "source_badge": "Yerel Akademik Sentez",
        "model": "Yerel Akademik Sentez",
        "text": yerel_metin,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _adli_kolaj_2x2_olustur(
    img_bgr: np.ndarray,
    face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    bg_patches: Optional[List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]] = None,
) -> np.ndarray:
    """Gemini Gorsel Adli icin 1024x1024 2x2 adli kolaj olusturur:
    [1] Tam gorsel, [2] Yatay ayna cevrilmis tam gorsel (selfie yazilarini duz okumak icin),
    [3] 1:1 orijinal cozunurluklu en detayli arka plan kirpimi (poster/yazi/raf/nesne),
    [4] 1:1 orijinal cozunurluklu yuz + sac-arka plan siniri kirpimi."""
    h, w = img_bgr.shape[:2]
    p_boyut = 512

    def _kare_sigdir(im: np.ndarray, etiket: str) -> np.ndarray:
        ih, iw = im.shape[:2]
        olcek = min(p_boyut / max(iw, 1), p_boyut / max(ih, 1))
        nw, nh = max(1, int(round(iw * olcek))), max(1, int(round(ih * olcek)))
        interp = cv2.INTER_AREA if olcek < 1.0 else cv2.INTER_LINEAR
        r = cv2.resize(im, (nw, nh), interpolation=interp)
        tuval = np.zeros((p_boyut, p_boyut, 3), dtype=np.uint8)
        y0 = (p_boyut - nh) // 2
        x0 = (p_boyut - nw) // 2
        tuval[y0 : y0 + nh, x0 : x0 + nw] = r
        cv2.rectangle(tuval, (0, 0), (p_boyut, 26), (10, 15, 28), -1)
        cv2.putText(tuval, etiket, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (125, 211, 252), 1, cv2.LINE_AA)
        return tuval

    p1 = _kare_sigdir(img_bgr, "1: TAM GORSEL")
    p2 = _kare_sigdir(cv2.flip(img_bgr, 1), "2: AYNA CEVRILMIS (YAZI OKU)")

    # Panel 3: En yuksek detayli arka plan bolgesinin 1:1 kirpimi (ayrica ayna cevrilmis yazi varsa okunur)
    if bg_patches:
        bx1, by1, bx2, by2 = bg_patches[0][1]
        bg_ham = img_bgr[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)]
    else:
        bg_ham = img_bgr[0 : max(1, h // 2), max(0, w // 2) : w]
    p3 = _kare_sigdir(bg_ham if bg_ham.size else img_bgr, "3: ARKA PLAN 1:1 DETAY")

    # Panel 4: Yuz + sac-arka plan siniri 1:1 kirpimi
    if face_boxes:
        fx1, fy1, fx2, fy2 = [int(round(float(v))) for v in face_boxes[0][:4]]
        fw, fh = max(1, fx2 - fx1), max(1, fy2 - fy1)
        cx, cy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
        kenar = int(round(max(fw, fh) * 1.45))
        x1 = max(0, cx - kenar // 2)
        y1 = max(0, cy - kenar // 2)
        x2 = min(w, cx + kenar // 2)
        y2 = min(h, cy + kenar // 2)
        yuz_ham = img_bgr[y1:y2, x1:x2]
    else:
        yuz_ham = img_bgr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    p4 = _kare_sigdir(yuz_ham if yuz_ham.size else img_bgr, "4: YUZ/SAC SINIRI 1:1")

    ust = np.hstack([p1, p2])
    alt = np.hstack([p3, p4])
    return np.vstack([ust, alt])


def gemini_gorsel_adli_analiz(
    img_bgr: np.ndarray,
    face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    bg_patches: Optional[List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]] = None,
) -> Optional[Dict[str, Any]]:
    """0 MB ek yerel RAM harcayarak Gemini Multimodal API üzerinden 2x2 adli kolaj ile
    yeni nesil difüzyon (Flux/Midjourney/Imagen/GPT-Image), arka plan yazı/nesne bozuklukları ve
    bölgesel AI düzenleme izlerini inceler. API anahtarı yoksa veya hata olursa None döner."""
    api_key = _gemini_api_key_al()
    if not api_key or img_bgr is None or img_bgr.size == 0:
        return None
    t0 = time.perf_counter()

    kolaj = _adli_kolaj_2x2_olustur(img_bgr, face_boxes=face_boxes, bg_patches=bg_patches)
    ok, buf = cv2.imencode(".jpg", kolaj, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok:
        return None
    jpeg_bytes = bytes(buf)

    sistem_istemi = (
        "Adli görüntü uzmanısın. Sana aynı fotoğrafın 2x2 adli inceleme kolajı veriliyor:\n"
        "- Panel 1: Tam görsel\n"
        "- Panel 2: Yatay ayna çevrilmiş tam görsel (ayna selfie dosyalarında yazı ters görünür; Panel 1 ve Panel 2'den yazının düz okunduğu paneli kullan)\n"
        "- Panel 3: En yüksek detaylı 1:1 arka plan kırpımı (poster/yazı/raf/nesne)\n"
        "- Panel 4: 1:1 yüz ve saç-arka plan sınırı kırpımı\n"
        "Şu 4 adli testi sırayla uygula:\n"
        "1) YAZI/POSTER/LOGO TESTİ: Arka plandaki tüm yazıları (düz okunan panelde) HARF HARF oku. "
        "Yazı sadece ters (ayna) görünüyor ama düz çevrilince doğru okunuyorsa bu DOĞALDIR ve AI kanıtı değildir. "
        "Düz çevrilmiş halde bile harfler bozuk, erimiş, anlamsız veya tutarsızsa bu güçlü AI üretim kanıtıdır.\n"
        "2) ARKA PLAN NESNE TESTİ: Panel 3'te raf, figür, bitki, duvar çizgisi, perde kıvrımı ve gölge tutarlılığını incele.\n"
        "3) CİLT & SAÇ SINIRI TESTİ: Panel 4'te sentetik pürüzsüzlük, yapay düşük-ışık yumuşaması, saç tellerinin duvara erimesi ve göz ışık yansıması asimetrisine bak.\n"
        "4) TÜM VÜCUT ANATOMİ/DÜZENLEME TESTİ: Yalnızca yüze veya tek bir yere değil TÜM VÜCUDA bak — "
        "yüz, boyun, omuz, kol uzunluğu, el/parmak sayısı ve bükümü, göğüs/üst gövde, bel/kalça, bacak ve duruş oranları. "
        "Hangi bölgede abartılı büyütme, deformasyon, ekstra/eksik parmak veya bölgesel AI düzenleme (inpainting) varsa onu tam adıyla manipule_bolge alanına yaz.\n"
        "Kalibrasyon: Gerçek doğal kamera fotoğrafı (yazılar düzgün, doğal vücut oranları ve cilt dokusu) -> 5-35; "
        "şüpheli/belirsiz -> 40-58; belirgin AI üretimi veya bölgesel vücut/arka plan manipülasyonu -> 65-98.\n"
        "SADECE geçerli JSON döndür: "
        '{"ai_risk_pct": <0-100 sayi>, "manipule_bolge": "<Yok | Yüz | Üst Gövde / Göğüs | El / Parmak / Kol | Bel / Kalça / Bacak | Tüm Vücut | Arka Plan | Tüm Görsel>", "bulgular": ["kisa bulgu 1", "kisa bulgu 2"], "ozet": "1 cumle Turkce ozet"}'
    )
    aday_modeller = [m for m in GEMINI_VISION_MODELS if _GEMINI_ATLA.get(m, 0.0) <= time.time()]
    if not aday_modeller:
        aday_modeller = list(GEMINI_VISION_MODELS)

    try:
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        img_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
    except Exception as init_err:
        GEMINI_SON_HATA["vis_last"] = f"init:{str(init_err).replace(api_key, '***')[:120]}"
        return None

    def _tek_model(model_adi: str) -> Tuple[str, Optional[Dict[str, Any]], str]:
        try:
            cfg_kwargs: Dict[str, Any] = {
                "temperature": 0.1,
                "max_output_tokens": 512,
                "response_mime_type": "application/json",
            }
            try:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
            except Exception:
                cfg_kwargs.pop("thinking_config", None)
                gen_cfg = types.GenerateContentConfig(**cfg_kwargs)
            try:
                resp = client.models.generate_content(
                    model=model_adi,
                    contents=[sistem_istemi, img_part],
                    config=gen_cfg,
                )
            except Exception as first_err:
                if "thinking" in str(first_err).lower() and "thinking_config" in cfg_kwargs:
                    cfg_kwargs.pop("thinking_config", None)
                    resp = client.models.generate_content(
                        model=model_adi,
                        contents=[sistem_istemi, img_part],
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                else:
                    raise
            ham = (getattr(resp, "text", None) or "").strip()
            if not ham:
                return model_adi, None, f"{model_adi}:bos_yanit"
            if ham.startswith("```"):
                ham = ham.strip("`").strip()
                if ham.lower().startswith("json"):
                    ham = ham[4:].strip()
            bas = ham.find("{")
            son = ham.rfind("}")
            if bas == -1 or son == -1 or son <= bas:
                return model_adi, None, f"{model_adi}:json_yok"
            veri = json.loads(ham[bas : son + 1])
            risk_val = float(np.clip(float(veri.get("ai_risk_pct", 0.0)), 0.0, 100.0))
            bulgular = [str(b).strip() for b in (veri.get("bulgular") or []) if str(b).strip()][:4]
            ozet_txt = str(veri.get("ozet") or "").strip()
            m_bolge = str(veri.get("manipule_bolge") or "").strip()
            if m_bolge.lower() in ("yok", "none", "null", "-"):
                m_bolge = ""
            return (
                model_adi,
                {
                    "ai_risk_pct": round(risk_val, 1),
                    "prob": round(risk_val / 100.0, 4),
                    "manipule_bolge": m_bolge,
                    "bulgular": bulgular,
                    "ozet": ozet_txt,
                    "model": model_adi,
                    "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                },
                "",
            )
        except Exception as hata:
            mesaj = str(hata).replace(api_key, "***")
            GEMINI_SON_HATA[f"vis:{model_adi}"] = mesaj[:200]
            if any(k in mesaj for k in ("429", "503", "too_many_requests", "service_unavailable", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                _GEMINI_ATLA[model_adi] = time.time() + 600.0
            kisa = mesaj.splitlines()[0][:40]
            return model_adi, None, f"{model_adi}:{kisa}"

    hatalar: List[str] = []
    yedek_sonuc: Optional[Dict[str, Any]] = None
    ilk_yedek_zamani: Optional[float] = None
    executor = ThreadPoolExecutor(max_workers=len(aday_modeller))
    try:
        pending = {executor.submit(_tek_model, m): m for m in aday_modeller}
        while pending:
            simdi = time.perf_counter()
            if yedek_sonuc is not None and ilk_yedek_zamani is not None:
                kalan = max(0.0, 3.5 - (simdi - ilk_yedek_zamani))
                kalan_toplam = max(0.0, GEMINI_VISION_TIMEOUT_SN - (simdi - t0))
                bekle = min(kalan, kalan_toplam)
                if bekle <= 0.0:
                    GEMINI_SON_HATA.pop("vis_last", None)
                    return yedek_sonuc
                # Yalnızca güçlü modellerin hâlâ çalışıp çalışmadığını kontrol et
                guclu_var = any(m in GEMINI_VISION_PREFERRED for m in pending.values())
                if not guclu_var:
                    GEMINI_SON_HATA.pop("vis_last", None)
                    return yedek_sonuc
            else:
                bekle = max(0.1, GEMINI_VISION_TIMEOUT_SN - (simdi - t0))
            try:
                tamam_olan = next(iter(as_completed(list(pending.keys()), timeout=bekle)))
            except FuturesTimeoutError:
                if yedek_sonuc is not None:
                    GEMINI_SON_HATA.pop("vis_last", None)
                    return yedek_sonuc
                hatalar.append(f"timeout_{GEMINI_VISION_TIMEOUT_SN:.0f}s")
                break
            m_adi = pending.pop(tamam_olan)
            try:
                _m, sonuc, err_txt = tamam_olan.result()
            except Exception as f_err:
                err_txt = f"{m_adi}:{str(f_err).replace(api_key, '***')[:40]}"
                sonuc = None
            if sonuc is not None:
                if m_adi in GEMINI_VISION_PREFERRED:
                    GEMINI_SON_HATA.pop("vis_last", None)
                    return sonuc
                if yedek_sonuc is None:
                    yedek_sonuc = sonuc
                    ilk_yedek_zamani = time.perf_counter()
            elif err_txt:
                hatalar.append(err_txt)
        if yedek_sonuc is not None:
            GEMINI_SON_HATA.pop("vis_last", None)
            return yedek_sonuc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if hatalar:
        GEMINI_SON_HATA["vis_last"] = " | ".join(hatalar)[:180]
    return None


# --- SAF SVG / HTML İNTERAKTİF GRAFİK BİLEŞENLERİ ---
def risk_gauge_svg(
    risk_pct: float, is_fake: bool, light_mode: bool = False, is_hybrid: bool = False
) -> str:
    risk = max(0.0, min(100.0, float(risk_pct)))
    if is_hybrid:
        color = "#d97706" if light_mode else "#f59e0b"
    else:
        color = ("#dc2626" if is_fake else "#059669") if light_mode else ("#ef4444" if is_fake else "#10b981")
    sub_col = "#475569" if light_mode else "#94a3b8"
    val_col = color
    r, cx, cy = 86.0, 110.0, 104.0
    arc_len = np.pi * r
    dash_off = arc_len * (1.0 - risk / 100.0)
    ang = np.pi * (1.0 - risk / 100.0)
    nx = cx + r * np.cos(ang)
    ny = cy - r * np.sin(ang)
    sub_lbl = (
        "KISMİ / HİBRİT AI İZİ"
        if is_hybrid
        else ("SAHTE / AI İZİ RİSKİ" if is_fake else "DOĞAL KAMERA PROFİLİ")
    )
    return f"""
    <svg viewBox="0 0 220 130" style="width:100%;max-width:260px;display:block;margin:0 auto;">
      <defs>
        <linearGradient id="gTrack{'L' if light_mode else 'D'}" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#10b981" stop-opacity="0.25"/>
          <stop offset="50%" stop-color="#f59e0b" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="#ef4444" stop-opacity="0.25"/>
        </linearGradient>
      </defs>
      <path d="M {cx-r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx+r:.1f} {cy:.1f}"
            fill="none" stroke="url(#gTrack{'L' if light_mode else 'D'})" stroke-width="16" stroke-linecap="round"/>
      <path d="M {cx-r:.1f} {cy:.1f} A {r:.1f} {r:.1f} 0 0 1 {cx+r:.1f} {cy:.1f}"
            fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
            stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{dash_off:.2f}"/>
      <line x1="{cx:.1f}" y1="{cy-r-9:.1f}" x2="{cx:.1f}" y2="{cy-r+9:.1f}"
            stroke="{sub_col}" stroke-width="2" stroke-dasharray="3 2"/>
      <circle cx="{nx:.1f}" cy="{ny:.1f}" r="6.5" fill="#ffffff" stroke="{color}" stroke-width="3"/>
      <text x="{cx:.1f}" y="{cy-22:.1f}" text-anchor="middle" font-size="27" font-weight="800" fill="{val_col}">%{risk:.1f}</text>
      <text x="{cx:.1f}" y="{cy-3:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{sub_col}">{sub_lbl}</text>
    </svg>
    <div style="display:flex;justify-content:space-between;max-width:240px;margin:2px auto 0;font-size:0.72rem;color:{sub_col};">
      <span>%0 Gerçek</span><span>%50 Eşik</span><span>%100 Sahte</span>
    </div>
    """


def model_bar_chart_html(
    yuz_var: bool,
    ort_c23: float,
    ort_c40: float,
    ort_ai95: float,
    ort_ai40: float,
    dis_ai_aktif: bool,
    ort_ai_dis: float,
    light_mode: bool = False,
    sahne_hibrit_aktif: bool = False,
    sahne_hibrit_skoru: float = 0.0,
    gate_srm_rgb: float = 0.5,
    gate_sinyal: float = 0.5,
    ms_sahne_hibrit: float = 0.0,
    hibrit_v2_aktif: bool = False,
    ort_v2_c23: float = 0.0,
    ort_v2_c40: float = 0.0,
    v2_gate_srm: float = 0.5,
    v2_gate_fft: float = 0.5,
    v2_temp_c23: float = 1.0,
    v2_temp_c40: float = 1.0,
) -> str:
    rows = []
    if yuz_var and hibrit_v2_aktif:
        rows.extend(
            [
                (
                    "Hibrit v2 (c23)",
                    f"SRM+RGB %{v2_gate_srm*100:.1f} | 2B FFT %{v2_gate_fft*100:.1f} • T={v2_temp_c23:.2f}",
                    True,
                    ort_v2_c23 * 100.0,
                ),
                (
                    "Hibrit v2 (c40)",
                    f"SRM+RGB %{v2_gate_srm*100:.1f} | 2B FFT %{v2_gate_fft*100:.1f} • T={v2_temp_c40:.2f}",
                    True,
                    ort_v2_c40 * 100.0,
                ),
            ]
        )
    if sahne_hibrit_aktif:
        rows.append(
            (
                "Özgün SahneHibritAg",
                f"SRM+RGB %{gate_srm_rgb*100:.1f} | FFT+ELA %{gate_sinyal*100:.1f} • {ms_sahne_hibrit:.1f} ms",
                True,
                sahne_hibrit_skoru * 100.0,
            )
        )
    rows.extend(
        [
            ("c23 (Face-Swap)", "1. Katman • Hafif Sıkıştırma", yuz_var, ort_c23 * 100.0),
            ("c40 (Face-Swap)", "1. Katman • Ağır Sıkıştırma", yuz_var, ort_c40 * 100.0),
            ("ai_q95 (AI Yüz)", "2. Katman • Yüksek Kalite", yuz_var, ort_ai95 * 100.0),
            ("ai_q40 (AI Yüz)", "2. Katman • Düşük Kalite", yuz_var, ort_ai40 * 100.0),
            ("Dış Referans ViT", "Ateeqq/ai-vs-human", dis_ai_aktif, ort_ai_dis * 100.0),
        ]
    )
    lbl_col = "#0f172a" if light_mode else "#e2e8f0"
    sub_col = "#475569" if light_mode else "#94a3b8"
    trk_bg = "#e2e8f0" if light_mode else "#17233b"
    thr_col = "rgba(15,23,42,0.45)" if light_mode else "rgba(248,250,252,0.45)"

    parts = []
    for name, sub, active, pct in rows:
        if not active:
            status_txt = BULUT_DIS_MODEL_ETIKET if name.startswith("Dış") else "Yüz Yok"
            parts.append(
                f"""
                <div class="hbar-row">
                  <div class="hbar-label" style="color:{lbl_col};">{name}<small style="color:{sub_col};">{sub}</small></div>
                  <div class="hbar-track" style="background:{trk_bg};">
                    <div class="hbar-threshold" style="background:{thr_col};"></div>
                    <div class="hbar-fill offline" style="width:0%;"></div>
                  </div>
                  <div class="hbar-val" style="color:{sub_col};font-size:0.74rem;">{status_txt}</div>
                </div>
                """
            )
        else:
            clamped = max(0.0, min(100.0, float(pct)))
            cls = "fake" if clamped >= 50.0 else "real"
            val_col = ("#dc2626" if light_mode else "#f87171") if cls == "fake" else ("#059669" if light_mode else "#34d399")
            parts.append(
                f"""
                <div class="hbar-row">
                  <div class="hbar-label" style="color:{lbl_col};">{name}<small style="color:{sub_col};">{sub}</small></div>
                  <div class="hbar-track" style="background:{trk_bg};">
                    <div class="hbar-threshold" style="background:{thr_col};"></div>
                    <div class="hbar-fill {cls}" style="width:{clamped:.1f}%;"></div>
                  </div>
                  <div class="hbar-val" style="color:{val_col};">%{clamped:.1f}</div>
                </div>
                """
            )
    return (
        '<div class="hbar-list">'
        + "".join(parts)
        + f'</div><div class="hbar-foot" style="color:{sub_col};">'
        + "<span>◀ %0 (Doğal / Gerçek)</span><span>|%50 Karar Eşiği|</span><span>%100 (Sahte / AI) ▶</span>"
        + "</div>"
    )


def video_timeline_svg(risks: List[float], selected_idx: int = 0, light_mode: bool = False) -> str:
    n = len(risks)
    if n <= 1:
        return ""
    W, H = 780.0, 195.0
    padL, padR, padT, padB = 42.0, 18.0, 16.0, 30.0
    plotW = W - padL - padR
    plotH = H - padT - padB
    axis_col = "#475569" if light_mode else "#94a3b8"
    grid_col = "rgba(15,23,42,0.14)" if light_mode else "rgba(148,163,184,0.22)"
    line_col = "#0284c7" if light_mode else "#38bdf8"

    pts = []
    for i, val in enumerate(risks):
        v = max(0.0, min(100.0, float(val)))
        x = padL + (i / (n - 1)) * plotW
        y = padT + plotH * (1.0 - v / 100.0)
        pts.append((x, y, v, i))

    line_d = " ".join(f"{'M' if k == 0 else 'L'} {x:.1f} {y:.1f}" for k, (x, y, _, _) in enumerate(pts))
    area_d = f"{line_d} L {pts[-1][0]:.1f} {padT+plotH:.1f} L {pts[0][0]:.1f} {padT+plotH:.1f} Z"

    y_grid = []
    for val in (0, 25, 50, 75, 100):
        y = padT + plotH * (1.0 - val / 100.0)
        is_t = val == 50
        y_grid.append(
            f'<line x1="{padL}" y1="{y:.1f}" x2="{W-padR}" y2="{y:.1f}" '
            f'stroke="{"#f59e0b" if is_t else grid_col}" stroke-width="{"1.5" if is_t else "1"}" '
            f'{"stroke-dasharray=\"5 4\"" if is_t else ""}/>'
            f'<text x="{padL-8}" y="{y+3.5:.1f}" text-anchor="end" font-size="10" '
            f'fill="{"#d97706" if is_t else axis_col}">%{val}</text>'
        )

    nodes = []
    for x, y, v, i in pts:
        is_sel = i == selected_idx
        dot_c = "#ef4444" if v >= 50.0 else "#10b981"
        show_t = i == 0 or i == n - 1 or (i + 1) % 4 == 0 or is_sel
        sel_mark = (
            f'<line x1="{x:.1f}" y1="{padT}" x2="{x:.1f}" y2="{padT+plotH:.1f}" stroke="{line_col}" stroke-width="1.4" stroke-dasharray="3 2"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8.5" fill="rgba(56,189,248,0.2)" stroke="{line_col}" stroke-width="1.8"/>'
            if is_sel
            else ""
        )
        tick_txt = (
            f'<text x="{x:.1f}" y="{H-8:.1f}" text-anchor="middle" font-size="10" '
            f'font-weight="{"800" if is_sel else "500"}" fill="{line_col if is_sel else axis_col}">K{i+1}</text>'
            if show_t
            else ""
        )
        nodes.append(
            f"{sel_mark}<circle cx=\"{x:.1f}\" cy=\"{y:.1f}\" r=\"{'5.2' if is_sel else '3.8'}\" "
            f"fill=\"{dot_c}\" stroke=\"{'#ffffff' if light_mode else '#0f172a'}\" stroke-width=\"1.4\">"
            f"<title>Kare {i+1}/{n}: %{v:.1f}</title></circle>{tick_txt}"
        )

    return f"""
    <svg viewBox="0 0 {W:.0f} {H:.0f}" style="width:100%;height:auto;display:block;">
      <defs>
        <linearGradient id="tlGrad{'L' if light_mode else 'D'}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{line_col}" stop-opacity="0.30"/>
          <stop offset="100%" stop-color="{line_col}" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      {''.join(y_grid)}
      <path d="{area_d}" fill="url(#tlGrad{'L' if light_mode else 'D'})"/>
      <path d="{line_d}" fill="none" stroke="{line_col}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
      {''.join(nodes)}
    </svg>
    """


def a4_rapor_html_uret(
    kaynak_ad: str,
    nihai_skor: float,
    yuz_var: bool,
    is_video: bool,
    kare_sayisi: int,
    ort_c23: float,
    ort_c40: float,
    ort_ai95: float,
    ort_ai40: float,
    dis_ai_aktif: bool,
    ort_ai_dis: float,
    tam_gorsel_skoru: float,
    anatomi_skoru: float,
    formul_metin: str,
    ms_toplam: float,
    uzman_yorum: Dict[str, Any],
    frame_risks: List[float],
    gradcam_uri: str,
    ela_uri: str,
    fft_uri: str,
    anatomy_uri: str,
    sahne_hibrit_aktif: bool = False,
    sahne_hibrit_skoru: float = 0.0,
    gate_srm_rgb: float = 0.5,
    gate_sinyal: float = 0.5,
    ms_sahne_hibrit: float = 0.0,
    hibrit_v2_aktif: bool = False,
    ort_v2_c23: float = 0.0,
    ort_v2_c40: float = 0.0,
    v2_gate_srm: float = 0.5,
    v2_gate_fft: float = 0.5,
    v2_temp_c23: float = 1.0,
    v2_temp_c40: float = 1.0,
    hibrit_manipulasyon: bool = False,
    anatomi_aktif: bool = False,
) -> str:
    sahte_mi = bool(hibrit_manipulasyon or (nihai_skor >= 0.5))
    karar_baslik = (
        "KISMİ / HİBRİT MANİPÜLASYON TESPİT EDİLDİ"
        if hibrit_manipulasyon
        else (
            "YAPAY ZEKÂ / DEEPFAKE İZİ TESPİT EDİLDİ"
            if sahte_mi
            else "BU GÖRÜNTÜ GERÇEK (Doğal Kamera Kaydı)"
        )
    )
    karar_renk = "#92400e" if hibrit_manipulasyon else ("#991b1b" if sahte_mi else "#065f46")
    karar_bg = "#fffbeb" if hibrit_manipulasyon else ("#fef2f2" if sahte_mi else "#ecfdf5")
    karar_border = "#d97706" if hibrit_manipulasyon else ("#dc2626" if sahte_mi else "#059669")
    tarih_str = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    gauge_svg = risk_gauge_svg(nihai_skor * 100.0, sahte_mi, light_mode=True, is_hybrid=hibrit_manipulasyon)
    bars_html = model_bar_chart_html(
        yuz_var,
        ort_c23,
        ort_c40,
        ort_ai95,
        ort_ai40,
        dis_ai_aktif,
        ort_ai_dis,
        light_mode=True,
        sahne_hibrit_aktif=sahne_hibrit_aktif,
        sahne_hibrit_skoru=sahne_hibrit_skoru,
        gate_srm_rgb=gate_srm_rgb,
        gate_sinyal=gate_sinyal,
        ms_sahne_hibrit=ms_sahne_hibrit,
        hibrit_v2_aktif=hibrit_v2_aktif,
        ort_v2_c23=ort_v2_c23,
        ort_v2_c40=ort_v2_c40,
        v2_gate_srm=v2_gate_srm,
        v2_gate_fft=v2_gate_fft,
        v2_temp_c23=v2_temp_c23,
        v2_temp_c40=v2_temp_c40,
    )
    timeline_block = ""
    if is_video and len(frame_risks) > 1:
        tl_svg = video_timeline_svg(frame_risks, 0, light_mode=True)
        tl_diffs = [abs(float(frame_risks[i]) - float(frame_risks[i - 1])) for i in range(1, len(frame_risks))]
        tl_d_ort = float(np.mean(tl_diffs)) if tl_diffs else 0.0
        tl_d_maks = float(max(tl_diffs)) if tl_diffs else 0.0
        timeline_block = f"""
        <div class="box">
          <h3>Video Kare Risk Zaman Çizelgesi ({kare_sayisi} Kare | Min %{min(frame_risks):.1f} / Maks %{max(frame_risks):.1f} | ΔRisk Ort: {tl_d_ort:.1f} / Maks: {tl_d_maks:.1f})</h3>
          {tl_svg}
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8"/>
<title>TÜBİTAK 2204-A Teknik Analiz Raporu — {html_lib.escape(kaynak_ad)}</title>
<style>
  @page {{ size: A4 portrait; margin: 12mm; }}
  * {{ box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
  body {{ font-family: "Segoe UI", Inter, Arial, sans-serif; color: #0f172a; background: #ffffff; margin: 0; padding: 18px; line-height: 1.48; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  .top {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 14px; }}
  .top h1 {{ font-size: 16pt; margin: 0; }}
  .meta {{ font-size: 9pt; color: #334155; text-align: right; }}
  .print-btn {{ background: #0f172a; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; font-weight: 700; cursor: pointer; margin-bottom: 12px; }}
  @media print {{ .print-btn {{ display: none; }} body {{ padding: 0; }} }}
  .verdict {{ background: {karar_bg}; border: 2px solid {karar_border}; border-radius: 12px; padding: 14px 18px; margin-bottom: 14px; }}
  .verdict h2 {{ margin: 0 0 4px 0; color: {karar_renk}; font-size: 13.5pt; }}
  .box {{ border: 1px solid #cbd5e1; border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; break-inside: avoid; }}
  .box h3 {{ margin: 0 0 8px 0; font-size: 10.5pt; color: #0f172a; }}
  .grid2 {{ display: grid; grid-template-columns: 0.9fr 1.4fr; gap: 12px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
  .img-card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 6px; text-align: center; font-size: 8.5pt; }}
  .img-card img {{ width: 100%; border-radius: 6px; display: block; margin-bottom: 4px; }}
  .hbar-list {{ display: flex; flex-direction: column; gap: 8px; }}
  .hbar-row {{ display: grid; grid-template-columns: 140px 1fr 52px; align-items: center; gap: 8px; }}
  .hbar-label {{ font-size: 8.5pt; font-weight: 700; }}
  .hbar-label small {{ display: block; font-size: 7.2pt; font-weight: 400; color: #475569; }}
  .hbar-track {{ position: relative; height: 12px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }}
  .hbar-threshold {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: #334155; }}
  .hbar-fill {{ height: 100%; border-radius: 999px; }}
  .hbar-fill.fake {{ background: #dc2626; }}
  .hbar-fill.real {{ background: #059669; }}
  .hbar-val {{ font-size: 8.5pt; font-weight: 800; text-align: right; }}
  .hbar-foot {{ display: flex; justify-content: space-between; font-size: 7.5pt; color: #475569; margin-top: 6px; border-top: 1px solid #e2e8f0; padding-top: 4px; }}
  .foot {{ font-size: 8pt; color: #475569; border-top: 1px solid #cbd5e1; padding-top: 8px; margin-top: 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <button class="print-btn" onclick="window.print()">🖨️ PDF Olarak Yazdır / Kaydet (A4)</button>
  <div class="top">
    <div>
      <h1>TÜBİTAK 2204-A — Deepfake &amp; AI Çok Ölçekli XAI Raporu</h1>
      <div style="font-size:9pt;color:#475569;">Hafif MobileNetV3-Small Çekirdek Modelleri + Grad-CAM + 2B FFT / ELA + MediaPipe</div>
    </div>
    <div class="meta">
      <div><strong>Tarih:</strong> {tarih_str}</div>
      <div><strong>Kaynak:</strong> {html_lib.escape(kaynak_ad)}</div>
      <div><strong>Süre:</strong> {ms_toplam:.1f} ms/kare</div>
    </div>
  </div>

  <div class="verdict">
    <h2>{karar_baslik} (Birleşik Risk: %{nihai_skor*100:.1f})</h2>
    <div style="font-size:9.5pt;">Formül: <code>{html_lib.escape(formul_metin.replace('`', ''))}</code></div>
  </div>

  <div class="box">
    <h3>TÜBİTAK Jüri &amp; AI Uzman Yorumu ({html_lib.escape(str(uzman_yorum.get('model', 'Yerel Akademik Sentez')))})</h3>
    <p style="margin:0;font-size:9.8pt;">{html_lib.escape(str(uzman_yorum.get('text', '')))}</p>
  </div>

  <div class="grid2">
    <div class="box">
      <h3>Birleşik Risk Göstergesi</h3>
      {gauge_svg}
    </div>
    <div class="box">
      <h3>Model Karşılaştırması (4 Çekirdek + Dış ViT)</h3>
      {bars_html}
    </div>
  </div>

  {timeline_block}

  <div class="box">
    <h3>Görsel Sinyal, Odak Haritası ve Anatomi Kanıtları</h3>
    <div class="grid4">
      <div class="img-card"><img src="{gradcam_uri}" alt="Grad-CAM"/><strong>Grad-CAM / Sahne</strong></div>
      <div class="img-card"><img src="{ela_uri}" alt="ELA"/><strong>ELA (Q=90)</strong></div>
      <div class="img-card"><img src="{fft_uri}" alt="2B FFT"/><strong>2B FFT Spektrumu</strong></div>
      <div class="img-card"><img src="{anatomy_uri}" alt="Anatomi"/><strong>MediaPipe Anatomi ({f'%{anatomi_skoru*100:.1f}' if anatomi_aktif else '%0.0 / Tespit Yok (Pasif)'})</strong></div>
    </div>
  </div>

  <div class="foot">
    KVKK Güvencesi: Bu rapor yalnızca yerel oturum analiz çıktılarından üretilmiştir; ham görseller harici sunucularda saklanmaz.
    Sonuç kesin hukuki hüküm değil, bilimsel karar destek çıktısıdır.
  </div>
</div>
</body>
</html>"""


# --- HERO ÜST BAŞLIK ---
donanim_kisa = f"{cihaz.upper()} ({torch.cuda.get_device_name(0)})" if cihaz == "cuda" else "CPU"
hibrit_v2_modeller = hibrit_v2_modelleri_getir(_AKTIF_MODEL_IMZA)
hibrit_v2_hazir = len(hibrit_v2_modeller) == 2
st.markdown(
    f"""
    <div class="cyber-hero">
      <div class="cyber-hero-top">
        <span class="cyber-badge">🛡️ TÜBİTAK 2204-A • İki Uzmanlı Çok Ölçekli XAI</span>
        <div class="cyber-pill-row">
          <span class="cyber-pill"><span class="cyber-dot"></span>{html_lib.escape(donanim_kisa)}</span>
          <span class="cyber-pill">HibritV2: {'Hazır' if hibrit_v2_hazir else 'Bekleniyor'}</span>
          <span class="cyber-pill">SahneHibritAg (Çoklu-Yama): {'Hazır' if sahne_hibrit_model is not None else 'Çevrimdışı'}</span>
          <span class="cyber-pill">4 Ana Model (AI v2)</span>
          <span class="cyber-pill">MediaPipe: {'Hazır' if (pose_lm or hand_lm) else 'Pasif'}</span>
          <span class="cyber-pill">Gemini Adli: {'Aktif' if gemini_hazir else 'Yerel Sentez'}</span>
        </div>
      </div>
      <div class="cyber-hero-title">Hafif ve Açıklanabilir Yapay Zekâ ile Çok Ölçekli Sahtecilik Tespiti</div>
      <div class="cyber-hero-sub">
        İki Uzmanlı Özgün Mimari: Yüz Uzmanı <code>CiftDalliHibritAgV2</code> (SRM+IBN + 2B FFT + Kalibrasyon) &amp; Çoklu-Yama Arka Plan Uzmanı <code>SahneHibritAg</code>
        &nbsp;|&nbsp; 4 MobileNetV3-Small (<code>c23</code>, <code>c40</code>, <code>ai_v2_q95</code>, <code>ai_v2_q40</code>) + 2×2 Görsel Adli + MediaPipe Anatomi
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- YAN MENÜ (SIDEBAR — TEMİZ KARTLAR) ---
dis_vit_sb_satir = (
    "<li><b>2×2 Görsel &amp; Arka Plan Adli Motoru (0 MB RAM):</b> Tam kare + ayna çevrilmiş yazı okuması + 1:1 arka plan detay + 1:1 yüz/saç sınırı incelemesi.</li>"
)
_mp_err_raw = str(getattr(_anatomi_modul, "MEDIAPIPE_SON_HATA", "") or "")[:45]
_mp_durum_txt = (
    "Hazır (Tam Vücut + El)"
    if (pose_lm or hand_lm)
    else (f"YuNet Yedek Aktif ({html_lib.escape(_mp_err_raw)})" if _mp_err_raw else "YuNet Yedek Aktif")
)
st.sidebar.markdown(
    f"""
    <div class="sb-card">
      <div class="sb-card-title">⚡ Sistem ve Donanım</div>
      <div><b>Aktif Donanım:</b> {html_lib.escape(donanim_kisa)}</div>
      <div><b>CiftDalliHibritAgV2 (Yüz):</b> {'Hazır (c23 & c40)' if hibrit_v2_hazir else 'Bekleniyor'}</div>
      <div><b>SahneHibritAg (Arka Plan/Sahne):</b> {'Hazır (Çoklu-Yama)' if sahne_hibrit_model is not None else 'Çevrimdışı'}</div>
      <div><b>Anatomi (Tam Vücut/El):</b> {_mp_durum_txt}</div>
      <div><b>Gemini 2×2 Görsel &amp; Jüri:</b> {'API Anahtarı Yüklü' if gemini_hazir else 'Yerel Akademik Motor'}</div>
    </div>
    <div class="sb-card">
      <div class="sb-card-title">🎯 Yüz Modelleri (Yüzlü — %55 / %48)</div>
      <ul>
        <li><b>Özgün CiftDalliHibritAgV2 (<code>v2_c23</code> &amp; <code>v2_c40</code>, 2,26 MB):</b><br/>
            %100 sıfırdan saf PyTorch: Sabit 5×5 SRM gürültü artığı + IBN + Coordinate Attention &amp; Luma/Kroma 2B FFT çapraz kapılı füzyon + Post-hoc Sıcaklık Kalibrasyonu (<code>T</code>).</li>
        <li><b>Face-Swap (<code>c23</code> &amp; <code>c40</code>, 6,22 MB):</b><br/>
            FF++ Deepfakes: <code>c23→c23</code> %93,4, <code>c23→c40</code> %79,6, <code>c40→c40</code> %83,5</li>
        <li><b>Sıfırdan AI Yüz (<code>ai_q95</code> &amp; <code>ai_q40</code>, 6,22 MB):</b><br/>
            <code>q95→q95</code> %99,5 (AUC 1,000), <code>q95→q40</code> %96,1, <code>q40→q40</code> %98,1</li>
      </ul>
    </div>
    <div class="sb-card">
      <div class="sb-card-title">🧩 Çok Ölçekli Karar Katmanları</div>
      <ul>
        <li><b>Özgün SahneHibritAg (Yüzlü %22 / Yüzsüz %100):</b> Sabit SRM+RGB + 2B FFT + Q=90 ELA Kapılı Dikkat Füzyonu (3,17 MB) — hem yüzlü sahne-öncelikli hem yüzsüz karelerde arka plan katmanı.</li>
        <li><b>Tam Görsel Sinyal Yedeği:</b> <code>ai_q95</code>/<code>ai_q40</code> + orijinal çözünürlükte 8×8 blok &amp; Q=90 ELA + 2B FFT.</li>
        {dis_vit_sb_satir}
        <li><b>Anatomik Oran Kontrolü (%10, yalnızca yüksek güvenli vücut/el tespit edilirse):</b> MediaPipe Pose &amp; Hands perspektif ve yumruk korumalı oran kontrolü.</li>
      </ul>
    </div>
    <div class="sb-warn">
      <b>Bilimsel Kapsam &amp; Etik/KVKK Notu:</b> Ana bilimsel bulgularımız 2×2 yüz deneyleri, E1–E5 doğrulama testleri ve Celeb-DF v2 dış testidir.
      Yüklenen görseller/videolar kalıcı olarak saklanmaz; müstehcen, çıplaklık içeren veya rıza dışı mahrem içerik yüklemek yasaktır ve tüm hukuki sorumluluk kullanıcıya aittir. Sonuç kesin hüküm değildir.
    </div>
    """,
    unsafe_allow_html=True,
)


def _ornek_bul(dosya_adi, fallback_glob):
    yerel = os.path.join(BASE_DIR, "ornekler", dosya_adi)
    if os.path.exists(yerel):
        return [yerel]
    return sorted(glob.glob(fallback_glob))


# --- KVKK AYDINLATMA, ETİK KULLANIM VE SORUMLULUK REDDİ (ZORUNLU ONAY) ---
with st.expander(
    "⚖️ KVKK Aydınlatma, Etik Kullanım Politikası ve Sorumluluk Reddi (Yükleme Öncesi Okuyunuz)",
    expanded=False,
):
    st.markdown(
        """
        **1. Gizlilik ve Veri Saklamama (6698 Sayılı KVKK):**
        Bu platforma yüklenen hiçbir fotoğraf, video, yüz/vücut görseli, biyometrik veri veya dosya adı sunucuda veya veritabanında **kalıcı olarak saklanmaz**. Dosyalar yalnızca geçici bellek (RAM) üzerinde anlık analiz edilir ve işlem tamamlandığında bellekten silinir. Anonim sergi günlüğüne yalnızca sayısal risk skorları ve işlem süresi kaydedilir.

        **2. Yasaklı ve Etik Dışı İçerikler:**
        Müstehcen, çıplaklık veya cinsel içerik barındıran, rıza dışı mahrem (ör. *deepnude* / özel hayat ihlali), 18 yaş altı bireylere (çocuklara) ait, kişilik haklarını ihlal eden veya Türkiye Cumhuriyeti yasalarına aykırı herhangi bir görsel/video yüklemek **kesinlikle yasaktır**.

        **3. Kullanıcının Hukuki ve Cezai Sorumluluğu (Sorumluluk Reddi):**
        Sisteme yüklenen tüm içeriklerin üçüncü kişilerin açık rızasına uygunluğu, telif hakları, 6698 sayılı KVKK ve 5237 sayılı Türk Ceza Kanunu kapsamındaki tüm hukuki ve cezai sorumluluğu **münhasıran içeriği yükleyen kullanıcıya aittir**. Proje ekibi, danışmanlar ve geliştiriciler, kullanıcıların yüklediği içeriklerden veya sistem çıktılarının kötüye kullanımından doğabilecek hiçbir sorumluluğu kabul etmez.

        **4. Üçüncü Taraf Yapay Zekâ Servisi Notu:**
        Canlı uzman yorumu ve görsel adli değerlendirme özelliği etkin olduğunda, teknik telemetri verileri (ve multimodal inceleme kapsamında geçici görsel verisi) yalnızca anlık yanıt üretmek amacıyla Google AI Studio (Gemini API) üzerinden işlenir ve tarafımızca depolanmaz.

        **5. Bilimsel Amaç ve Kesin Hüküm Olmama:**
        Bu uygulama TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması kapsamında geliştirilmiş akademik bir araştırma ve karar destek prototipidir; ürettiği olasılık skorları hukuki delil veya kesin hüküm niteliği taşımaz.
        """
    )

kvkk_etik_onay = st.checkbox(
    "⚖️ KVKK Aydınlatma, Etik Kullanım Politikası ve Sorumluluk Reddi metnini okudum; yükleyeceğim içeriğin müstehcen/çıplaklık içeren, yasa dışı veya rıza dışı mahrem bir materyal olmadığını ve tüm hukuki sorumluluğun tarafıma ait olduğunu kabul ediyorum.",
    value=False,
    key="kvkk_etik_onay_cb",
)

# --- DOSYA YÜKLEYİCİ + HAZIR ÖRNEK SEÇİCİ ---
up_col1, up_col2 = st.columns([3, 2], gap="medium")
with up_col1:
    yuklenen = st.file_uploader(
        "Fotoğraf (.jpg, .png, .webp — yüzlü veya yüzsüz) ya da video (.mp4, .avi, .mov) yükleyin",
        type=["jpg", "jpeg", "png", "webp", "mp4", "avi", "mov"],
        disabled=not kvkk_etik_onay,
        help="Dosya yükleyebilmek için önce yukarıdaki KVKK ve Etik Kullanım onay kutusunu işaretlemeniz gerekmektedir.",
    )
    if not kvkk_etik_onay:
        st.caption("🔒 Kendi dosyanızı yüklemek için yukarıdaki **KVKK ve Etik Kullanım** onay kutusunu işaretleyin (sağdaki hazır TÜBİTAK örneklerini doğrudan deneyebilirsiniz).")
with up_col2:
    ornek_secenekler = {
        "Yüklenen Dosyayı Kullan": None,
        "Örnek 1: FaceForensics++ Deepfake Yüz (c23 Fake)": _ornek_bul(
            "ornek_1_c23_fake.png",
            os.path.join(BASE_DIR, "islenmis", "test", "c23", "fake", "*.png"),
        ),
        "Örnek 2: Sıfırdan AI Üretimi Yüz (q95 AI Fake)": _ornek_bul(
            "ornek_2_ai_q95_fake.png",
            os.path.join(BASE_DIR, "islenmis_ai", "test", "q95", "ai_fake", "*.png"),
        ),
        "Örnek 3: Gerçek Kamera/Video Yüzü (c23 Real)": _ornek_bul(
            "ornek_3_c23_real.png",
            os.path.join(BASE_DIR, "islenmis", "test", "c23", "real", "*.png"),
        ),
    }
    secilen_ornek_ad = st.selectbox(
        "Veya sergi / hızlı test için hazır örnek seçin:",
        options=list(ornek_secenekler.keys()),
        index=0,
    )

aktif_veri_kaynagi = None
kaynak_etiket = ""
if yuklenen is not None:
    aktif_veri_kaynagi = ("upload", yuklenen)
    kaynak_etiket = yuklenen.name
elif secilen_ornek_ad != "Yüklenen Dosyayı Kullan":
    adaylar = ornek_secenekler.get(secilen_ornek_ad) or []
    if adaylar:
        aktif_veri_kaynagi = ("ornek", adaylar[0])
        kaynak_etiket = secilen_ornek_ad
    else:
        st.warning("Seçilen hazır örnek dosyası diskte bulunamadı.")

if aktif_veri_kaynagi is not None:
    kaynak_tipi, kaynak_deger = aktif_veri_kaynagi
    kare_kayitlari: List[Dict[str, Any]] = []
    ms_yunet = 0.0
    veri_hash = ""
    is_video = False
    okuma_hatasi: Optional[str] = None

    try:
        if kaynak_tipi == "upload":
            dosya_adi = (kaynak_deger.name or "").strip()
            ext = os.path.splitext(dosya_adi)[1].lower()
            if ext not in (DESTEKLENEN_GORSEL_UZANTILARI | DESTEKLENEN_VIDEO_UZANTILARI):
                okuma_hatasi = (
                    "Desteklenmeyen dosya formatı. Lütfen .jpg, .jpeg, .png, .webp, .mp4, .avi veya .mov dosyası yükleyin."
                )
            else:
                ham_icerik = kaynak_deger.read()
                if not ham_icerik:
                    okuma_hatasi = "Yüklenen dosya boş görünüyor. Lütfen geçerli bir görsel veya video seçin."
                elif len(ham_icerik) > MAX_DOSYA_MB * 1024 * 1024:
                    okuma_hatasi = f"Dosya boyutu {MAX_DOSYA_MB} MB sınırını aşıyor."
                else:
                    veri_hash = hashlib.md5(ham_icerik).hexdigest()
                    if ext in DESTEKLENEN_VIDEO_UZANTILARI:
                        is_video = True
                        tmp_yol = None
                        try:
                            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                                tmp.write(ham_icerik)
                                tmp_yol = tmp.name
                            kare_kayitlari, ms_yunet = video_kareleri(tmp_yol, adet=24)
                        finally:
                            if tmp_yol and os.path.exists(tmp_yol):
                                try:
                                    os.remove(tmp_yol)
                                except OSError:
                                    pass
                        if not kare_kayitlari:
                            okuma_hatasi = (
                                "Video dosyası çözümlenemedi veya geçerli kare okunamadı. "
                                "Lütfen standart H.264/MP4 kodlamalı bir video deneyin."
                            )
                    else:
                        img = None
                        try:
                            with Image.open(io.BytesIO(ham_icerik)) as _pil_im:
                                _pil_im = ImageOps.exif_transpose(_pil_im)
                                img = cv2.cvtColor(np.array(_pil_im.convert("RGB")), cv2.COLOR_RGB2BGR)
                        except Exception:
                            img = cv2.imdecode(np.frombuffer(ham_icerik, np.uint8), cv2.IMREAD_COLOR)
                        if img is None or img.size == 0:
                            okuma_hatasi = (
                                "Görsel dosyası bozuk veya okunamıyor. Lütfen geçerli bir JPG, PNG veya WEBP dosyası yükleyin."
                            )
                        else:
                            yuzler, ms_yunet, y_meta = yuzleri_tespit_et_ve_sure(img)
                            kare_kayitlari = [
                                {
                                    "kaynak_idx": 0,
                                    "ham": img,
                                    "yuz": yuzler[0]["bgr"] if yuzler else None,
                                    "faces": yuzler,
                                    "face_w": yuzler[0]["face_w"] if yuzler else 0,
                                    "face_h": yuzler[0]["face_h"] if yuzler else 0,
                                    "face_count": y_meta["face_count"],
                                    "face_area_ratio": y_meta["face_area_ratio"],
                                }
                            ]
        else:
            ornek_yol = kaynak_deger
            veri_hash = hashlib.md5(ornek_yol.encode("utf-8")).hexdigest()
            img = cv2.imread(ornek_yol)
            if img is None or img.size == 0:
                okuma_hatasi = "Hazır örnek görseli okunamadı."
            else:
                yuzler, ms_yunet, y_meta = yuzleri_tespit_et_ve_sure(img)
                kare_kayitlari = [
                    {
                        "kaynak_idx": 0,
                        "ham": img,
                        "yuz": yuzler[0]["bgr"] if yuzler else None,
                        "faces": yuzler,
                        "face_w": yuzler[0]["face_w"] if yuzler else 0,
                        "face_h": yuzler[0]["face_h"] if yuzler else 0,
                        "face_count": y_meta["face_count"],
                        "face_area_ratio": y_meta["face_area_ratio"],
                    }
                ]
    except Exception as exc:
        okuma_hatasi = f"Dosya işlenirken beklenmeyen bir hata oluştu: {exc}"

    if okuma_hatasi:
        st.error(f"⚠️ {okuma_hatasi}")
    elif not kare_kayitlari:
        st.warning("⚠️ Analiz edilecek geçerli kare bulunamadı.")
    else:
        try:
            with st.container(), st.status(
                "Çok ölçekli analiz yürütülüyor (4 Ana Model, Tam Sahne 2B FFT/ELA, MediaPipe, Dış ViT & Jüri Yorumu)...",
                expanded=True,
            ) as analiz_durum:
                kareler = [k["yuz"] for k in kare_kayitlari if k["yuz"] is not None]
                tam_kareler = [k["ham"] for k in kare_kayitlari]
                yuz_var = len(kareler) > 0

                # 1) YÜZ KATMANI (Çoklu yüz: en iyi 4 doğrulanmış yüzün ağırlıklı analizi + CiftDalliHibritAgV2)
                hibrit_v2_modeller = hibrit_v2_modelleri_getir(_AKTIF_MODEL_IMZA)
                hibrit_v2_hazir = len(hibrit_v2_modeller) == 2
                sonuc: Dict[str, List[Tuple[float, float, float]]] = {
                    k: [] for k in ("c23", "c40", "ai_q95", "ai_q40")
                }
                hibrit_v2_sonuc: Dict[str, List[Dict[str, float]]] = {
                    "v2_c23": [],
                    "v2_c40": [],
                }
                kare_yuz_agirlikli: List[Optional[float]] = []
                kare_yuz_detaylar: List[List[Dict[str, Any]]] = []
                for k_rec in kare_kayitlari:
                    k_faces = k_rec.get("faces") or []
                    if k_faces:
                        w_top = 0.0
                        s_top = 0.0
                        detay_liste = []
                        for fy in k_faces:
                            f_w_rank = float(fy.get("rank_weight", 1.0))
                            f_scores = {}
                            for mk in ("c23", "c40", "ai_q95", "ai_q40"):
                                p_val, ms_val = olasilik_ve_sure(modeller[mk], fy["bgr"])
                                sonuc[mk].append((p_val, ms_val, f_w_rank))
                                f_scores[mk] = p_val
                            f_hv2_detay: Optional[Dict[str, float]] = None
                            if hibrit_v2_hazir:
                                r23 = hibrit_v2_olasilik_ve_kapi(hibrit_v2_modeller["v2_c23"], fy["bgr"])
                                r40 = hibrit_v2_olasilik_ve_kapi(hibrit_v2_modeller["v2_c40"], fy["bgr"])
                                if r23 is not None and r40 is not None:
                                    hibrit_v2_sonuc["v2_c23"].append({**r23, "rank_weight": f_w_rank})
                                    hibrit_v2_sonuc["v2_c40"].append({**r40, "rank_weight": f_w_rank})
                                    f_scores["v2_c23"] = r23["prob"]
                                    f_scores["v2_c40"] = r40["prob"]
                                    f_hv2_detay = {
                                        "c23_prob": r23["prob"],
                                        "c40_prob": r40["prob"],
                                        "avg_prob": 0.5 * (r23["prob"] + r40["prob"]),
                                        "gate_srm_rgb": 0.5 * (r23["gate_srm_rgb"] + r40["gate_srm_rgb"]),
                                        "gate_fft": 0.5 * (r23["gate_fft"] + r40["gate_fft"]),
                                        "temp_c23": r23["temperature"],
                                        "temp_c40": r40["temperature"],
                                        "ms": r23["ms"] + r40["ms"],
                                    }
                            fs_mv3_f = 0.5 * (f_scores["c23"] + f_scores["c40"])
                            ai_mv3_f = 0.5 * (f_scores["ai_q95"] + f_scores["ai_q40"])
                            fs_ens_f = (
                                0.85 * max(fs_mv3_f, f_hv2_detay["avg_prob"])
                                + 0.15 * min(fs_mv3_f, f_hv2_detay["avg_prob"])
                                if f_hv2_detay is not None
                                else fs_mv3_f
                            )
                            f_comb = max(fs_ens_f, ai_mv3_f)
                            w_top += f_w_rank
                            s_top += f_w_rank * f_comb
                            detay_liste.append(
                                {
                                    **fy,
                                    "face_scores": f_scores,
                                    "face_hybrid_v2": f_hv2_detay,
                                    "combined_score": f_comb,
                                }
                            )
                        kare_yuz_agirlikli.append(s_top / w_top if w_top > 0 else None)
                        kare_yuz_detaylar.append(detay_liste)
                    else:
                        kare_yuz_agirlikli.append(None)
                        kare_yuz_detaylar.append([])

                yuz_skoru = 0.0
                ort_c23 = ort_c40 = ort_ai95 = ort_ai40 = 0.0
                ort_v2_c23 = ort_v2_c40 = ort_v2_birlesik = 0.0
                ort_v2_gate_srm = ort_v2_gate_fft = 0.5
                v2_temp_c23 = v2_temp_c40 = 1.0
                ms_4model_toplam = 0.0
                ms_hibrit_v2_toplam = 0.0
                hibrit_v2_aktif = False
                if yuz_var:
                    ort_map = {}
                    for mk in ("c23", "c40", "ai_q95", "ai_q40"):
                        w_arr = np.array([r[2] for r in sonuc[mk]], dtype=np.float64)
                        p_arr = np.array([r[0] for r in sonuc[mk]], dtype=np.float64)
                        ort_map[mk] = (
                            float(np.average(p_arr, weights=w_arr))
                            if w_arr.sum() > 0
                            else float(np.mean(p_arr))
                        )
                    ort_c23 = ort_map["c23"]
                    ort_c40 = ort_map["c40"]
                    ort_ai95 = ort_map["ai_q95"]
                    ort_ai40 = ort_map["ai_q40"]
                    ms_4model_toplam = float(
                        sum(
                            np.median([r[1] for r in sonuc[mk]])
                            for mk in ("c23", "c40", "ai_q95", "ai_q40")
                        )
                    )
                    if hibrit_v2_sonuc["v2_c23"] and hibrit_v2_sonuc["v2_c40"]:
                        hibrit_v2_aktif = True
                        for h_mk in ("v2_c23", "v2_c40"):
                            hk = hibrit_v2_sonuc[h_mk]
                            hw = np.array([r["rank_weight"] for r in hk], dtype=np.float64)
                            hp = np.array([r["prob"] for r in hk], dtype=np.float64)
                            ort_map[h_mk] = (
                                float(np.average(hp, weights=hw))
                                if hw.sum() > 0
                                else float(np.mean(hp))
                            )
                            ms_hibrit_v2_toplam += float(np.median([r["ms"] for r in hk]))
                        ort_v2_c23 = ort_map["v2_c23"]
                        ort_v2_c40 = ort_map["v2_c40"]
                        ort_v2_birlesik = 0.5 * (ort_v2_c23 + ort_v2_c40)
                        ort_v2_gate_srm = 0.5 * (
                            float(np.mean([r["gate_srm_rgb"] for r in hibrit_v2_sonuc["v2_c23"]]))
                            + float(np.mean([r["gate_srm_rgb"] for r in hibrit_v2_sonuc["v2_c40"]]))
                        )
                        ort_v2_gate_fft = 0.5 * (
                            float(np.mean([r["gate_fft"] for r in hibrit_v2_sonuc["v2_c23"]]))
                            + float(np.mean([r["gate_fft"] for r in hibrit_v2_sonuc["v2_c40"]]))
                        )
                        v2_temp_c23 = float(hibrit_v2_sonuc["v2_c23"][0]["temperature"])
                        v2_temp_c40 = float(hibrit_v2_sonuc["v2_c40"][0]["temperature"])
                    fs_mv3 = 0.5 * (ort_c23 + ort_c40)
                    ai_mv3 = 0.75 * max(ort_ai95, ort_ai40) + 0.25 * min(ort_ai95, ort_ai40)
                    fs_ens = (
                        0.85 * max(fs_mv3, ort_v2_birlesik) + 0.15 * min(fs_mv3, ort_v2_birlesik)
                        if hibrit_v2_aktif
                        else fs_mv3
                    )
                    yuz_skoru = float(max(fs_ens, ai_mv3))

                # 2) TAM GÖRSEL SİNYALİ (2B FFT + ELA) + ÇOKLU-YAMA ARKA PLAN SAHNEHİBRİTAG
                tam_analizler = [tam_gorsel_analiz_et(f) for f in tam_kareler]
                tam_gorsel_skoru = float(
                    np.mean([a["tam_gorsel_skoru"] for a in tam_analizler])
                )
                ort_tam_q95 = 0.0
                ort_tam_q40 = 0.0
                ort_tam_yf = float(np.mean([a["yf_oran"] for a in tam_analizler]))
                ort_tam_ela = float(np.mean([a["ela_ort"] for a in tam_analizler]))
                ms_tam_gorsel = float(np.median([a["ms_toplam"] for a in tam_analizler]))

                sahne_hibrit_kareler: List[Optional[Dict[str, float]]] = []
                ilk_kare_bg_yamalar: List[Tuple[np.ndarray, Tuple[int, int, int, int], float]] = []
                ilk_kare_yuz_kutulari: List[Tuple[int, int, int, int]] = []
                arka_plan_max_skorlar: List[float] = []
                for idx_sh, k_rec in enumerate(kare_kayitlari):
                    k_kutular = [f["bbox"] for f in (k_rec.get("faces") or []) if f.get("bbox")]
                    bg_yamalar = arka_plan_yamalari_cikar(k_rec["ham"], face_boxes=k_kutular, top_k=3, yama_boyut=224)
                    if idx_sh == 0:
                        ilk_kare_bg_yamalar = bg_yamalar
                        ilk_kare_yuz_kutulari = k_kutular
                    if sahne_hibrit_model is not None:
                        tam_sh = sahne_hibrit_olasilik_ve_kapi(sahne_hibrit_model, k_rec["ham"])
                        if tam_sh is not None:
                            yama_probs: List[float] = []
                            yama_ms = 0.0
                            for y_img, _y_box, _y_en in bg_yamalar:
                                y_res = sahne_hibrit_olasilik_ve_kapi(sahne_hibrit_model, y_img)
                                if y_res is not None:
                                    yama_probs.append(float(y_res["prob"]))
                                    yama_ms += float(y_res["ms"])
                            if yama_probs:
                                ort_yama = float(np.mean(yama_probs))
                                max_yama = float(max(yama_probs))
                                arka_plan_max_skorlar.append(max_yama)
                                birlesik_sh_prob = float(np.clip(0.65 * float(tam_sh["prob"]) + 0.35 * ort_yama, 0.0, 1.0))
                                tam_sh = dict(tam_sh)
                                tam_sh["tam_prob"] = float(tam_sh["prob"])
                                tam_sh["arka_plan_ort"] = ort_yama
                                tam_sh["arka_plan_max"] = max_yama
                                tam_sh["prob"] = birlesik_sh_prob
                                tam_sh["ms"] = float(tam_sh["ms"]) + yama_ms
                            sahne_hibrit_kareler.append(tam_sh)
                        else:
                            sahne_hibrit_kareler.append(None)
                    else:
                        sahne_hibrit_kareler.append(None)

                gecerli_sh = [r for r in sahne_hibrit_kareler if r is not None]
                sahne_hibrit_aktif = len(gecerli_sh) > 0
                sahne_hibrit_skoru = (
                    float(np.mean([r["prob"] for r in gecerli_sh]))
                    if sahne_hibrit_aktif
                    else 0.0
                )
                ort_arka_plan_max = float(np.mean(arka_plan_max_skorlar)) if arka_plan_max_skorlar else 0.0
                ms_sahne_hibrit = (
                    float(np.median([r["ms"] for r in gecerli_sh]))
                    if sahne_hibrit_aktif
                    else 0.0
                )
                ort_gate_srm_rgb = (
                    float(np.mean([r["gate_srm_rgb"] for r in gecerli_sh]))
                    if sahne_hibrit_aktif
                    else 0.5
                )
                ort_gate_sinyal = (
                    float(np.mean([r["gate_sinyal"] for r in gecerli_sh]))
                    if sahne_hibrit_aktif
                    else 0.5
                )

                # 3) MEDIAPIPE + YUNET ÜST-GÖVDE/GÖĞÜS ANATOMİ KATMANI (Bulutta MediaPipe pasifse YuNet yedek devreye girer)
                anatomi_analizler = [
                    _guvenli_anatomi_analiz(
                        k_rec["ham"],
                        face_boxes=[f["bbox"] for f in (k_rec.get("faces") or []) if f.get("bbox")],
                    )
                    for k_rec in kare_kayitlari
                ]
                anatomi_bolgeler = [
                    str(a.get("manipule_bolge") or "").strip()
                    for a in anatomi_analizler
                    if str(a.get("manipule_bolge") or "").strip()
                ]
                anatomi_manipule_bolge = anatomi_bolgeler[0] if anatomi_bolgeler else ""
                anatomi_aktif_kareler = [
                    float(a["anatomi_skoru"])
                    for a in anatomi_analizler
                    if bool(a.get("has_anatomy", bool(a["pose_bulundu"]) or int(a["el_sayisi"]) > 0))
                ]
                anatomi_vucut_el_var = len(anatomi_aktif_kareler) > 0
                anatomi_skoru = float(np.mean(anatomi_aktif_kareler)) if anatomi_vucut_el_var else 0.0
                ms_mediapipe = float(
                    np.median([a["ms_anatomi"] for a in anatomi_analizler])
                )

                # 4) DIŞ REFERANS ViT MODELİ (Sahne öncelikli/çoklu yüzde tam sahne üzerinden)
                dis_vit_kare: List[Optional[float]] = []
                dis_vit_sureler: List[float] = []
                if ai_pipe is not None:
                    for k_rec in kare_kayitlari:
                        try:
                            k_faces = k_rec.get("faces") or []
                            k_kucuk = bool(k_faces) and all(f["is_low_res"] for f in k_faces)
                            k_profil = bool(k_faces) and bool(k_faces[0].get("is_profile", False))
                            k_baskin = bool(k_faces) and (
                                float(k_rec.get("face_area_ratio", 0.0)) < YUZ_ALAN_ORAN_ESIGI
                            )
                            k_oncelik = k_kucuk or k_profil or k_baskin
                            hedef_img = (
                                k_rec["yuz"]
                                if (k_rec["yuz"] is not None and not k_oncelik and len(k_faces) == 1)
                                else k_rec["ham"]
                            )
                            p_d, ms_d = genel_ai_olasilik(ai_pipe, hedef_img)
                            dis_vit_kare.append(p_d)
                            dis_vit_sureler.append(ms_d)
                        except Exception:
                            dis_vit_kare.append(None)
                else:
                    dis_vit_kare = [None] * len(kare_kayitlari)

                gecerli_vit = [v for v in dis_vit_kare if v is not None]
                dis_ai_aktif = len(gecerli_vit) > 0
                ort_ai_dis = float(np.mean(gecerli_vit)) if dis_ai_aktif else 0.0
                ms_ai_dis = float(np.median(dis_vit_sureler)) if dis_vit_sureler else 0.0

                # AŞAMA 3 & 4: KÜÇÜK YÜZ (<80px), YAN PROFİL (yaw >= 0.42), ARKA PLAN BASKINLIĞI (<%2) & KALABALIK SAHNE
                yuzlu_kayitlar = [k for k in kare_kayitlari if k.get("faces")]
                if yuzlu_kayitlar:
                    rep_fw = int(round(float(np.median([int(k.get("face_w", 0)) for k in yuzlu_kayitlar]))))
                    rep_fh = int(round(float(np.median([int(k.get("face_h", 0)) for k in yuzlu_kayitlar]))))
                    rep_yaw = float(np.median([float(k["faces"][0].get("yaw_ratio", 0.0)) for k in yuzlu_kayitlar]))
                    rep_area_ratio = float(np.median([float(k.get("face_area_ratio", 0.0)) for k in yuzlu_kayitlar]))
                    kucuk_yuz_korumasi = all(all(f["is_low_res"] for f in k["faces"]) for k in yuzlu_kayitlar)
                    yan_profil_korumasi = any(bool(k["faces"][0].get("is_profile", False)) for k in yuzlu_kayitlar)
                    sahne_baskin_korumasi = rep_area_ratio < YUZ_ALAN_ORAN_ESIGI
                else:
                    rep_fw, rep_fh, rep_yaw, rep_area_ratio = 0, 0, 0.0, 0.0
                    kucuk_yuz_korumasi = False
                    yan_profil_korumasi = False
                    sahne_baskin_korumasi = False

                max_face_count = max((int(k.get("face_count", 0)) for k in kare_kayitlari), default=0)
                sahne_oncelikli = yuz_var and (kucuk_yuz_korumasi or yan_profil_korumasi or sahne_baskin_korumasi)

                oncelikli_katman_etiket = (
                    "Özgün SahneHibritAg ve Dış ViT katmanları"
                    if dis_ai_aktif
                    else ("Özgün SahneHibritAg (Sahne/Arka Plan) katmanı" if sahne_hibrit_aktif else "Tam Sahne sinyal katmanı")
                )
                low_res_uyari = (
                    f"Düşük çözünürlüklü yüz tespit edildi ({rep_fw}x{rep_fh} px); büyütme bozulmasına karşı "
                    f"{oncelikli_katman_etiket} önceliklendirildi."
                    if kucuk_yuz_korumasi
                    else ""
                )
                profil_uyari = (
                    f"Yan profil / açılı yüz tespit edildi (yaw={rep_yaw:.2f}); {oncelikli_katman_etiket} önceliklendirildi."
                    if yan_profil_korumasi
                    else ""
                )
                sahne_baskin_uyari = (
                    f"Arka plan / sahne baskın (yüz alanı görselin %2'sinden küçük: %{rep_area_ratio*100:.2f}); "
                    f"{oncelikli_katman_etiket} önceliklendirildi."
                    if sahne_baskin_korumasi
                    else ""
                )
                kalabalik_not = (
                    f"Kalabalık sahne ({max_face_count} geçerli yüz tespit edildi; ilk {min(max_face_count, MAX_YUZ_SAYISI)} yüz ağırlıklı analiz edildi)"
                    if max_face_count > 1
                    else ""
                )

                # KARE BAZLI BİRLEŞİK RİSK LİSTESİ (Video Zaman Çizelgesi için)
                frame_risks_pct: List[float] = []
                for idx_k in range(len(kare_kayitlari)):
                    yk = kare_yuz_agirlikli[idx_k]
                    s_val = float(tam_analizler[idx_k]["tam_gorsel_skoru"])
                    sh_k = sahne_hibrit_kareler[idx_k]
                    etkin_s_k = float(sh_k["prob"]) if sh_k is not None else s_val
                    a_var_k = bool(
                        anatomi_analizler[idx_k].get(
                            "has_anatomy",
                            bool(anatomi_analizler[idx_k]["pose_bulundu"])
                            or int(anatomi_analizler[idx_k]["el_sayisi"]) > 0,
                        )
                    )
                    a_val = float(anatomi_analizler[idx_k]["anatomi_skoru"]) if a_var_k else 0.0
                    v_val = dis_vit_kare[idx_k]
                    k_rec = kare_kayitlari[idx_k]
                    k_faces = k_rec.get("faces") or []
                    k_oncelik = bool(k_faces) and (
                        all(f["is_low_res"] for f in k_faces)
                        or bool(k_faces[0].get("is_profile", False))
                        or (float(k_rec.get("face_area_ratio", 0.0)) < YUZ_ALAN_ORAN_ESIGI)
                    )
                    if yk is not None:
                        if k_oncelik:
                            if a_var_k:
                                rk = (
                                    0.20 * yk + 0.40 * etkin_s_k + 0.30 * v_val + 0.10 * a_val
                                    if v_val is not None
                                    else 0.20 * yk + 0.70 * etkin_s_k + 0.10 * a_val
                                )
                            else:
                                rk = (
                                    0.20 * yk + 0.45 * etkin_s_k + 0.35 * v_val
                                    if v_val is not None
                                    else 0.25 * yk + 0.75 * etkin_s_k
                                )
                        elif a_var_k:
                            rk = 0.48 * yk + 0.37 * etkin_s_k + 0.15 * a_val
                        else:
                            rk = 0.55 * yk + 0.45 * etkin_s_k
                    elif sh_k is not None:
                        sh_p = float(sh_k["prob"])
                        if a_var_k:
                            if v_val is not None:
                                rk = 0.55 * sh_p + 0.35 * v_val + 0.10 * a_val
                            else:
                                rk = 0.90 * sh_p + 0.10 * a_val
                        else:
                            if v_val is not None:
                                rk = 0.60 * sh_p + 0.40 * v_val
                            else:
                                rk = 1.00 * sh_p
                    else:
                        if a_var_k:
                            rk = (
                                0.70 * s_val + 0.20 * v_val + 0.10 * a_val
                                if v_val is not None
                                else 0.90 * s_val + 0.10 * a_val
                            )
                        else:
                            rk = (
                                0.75 * s_val + 0.25 * v_val
                                if v_val is not None
                                else 1.00 * s_val
                            )
                    frame_risks_pct.append(round(rk * 100.0, 1))

                # NİHAİ BİRLEŞİK KARAR FORMÜLÜ (Çoklu-yama arka plan + yüz + anatomi)
                etkin_sahne_skoru = sahne_hibrit_skoru if sahne_hibrit_aktif else tam_gorsel_skoru
                sahne_katman_etiket = "SahneHibritAg" if sahne_hibrit_aktif else "Sahne"
                ana_ag = "%15 Ağırlık" if anatomi_vucut_el_var else "%0 (Pasif)"
                arka_plan_yama_var = len(arka_plan_max_skorlar) > 0
                if yuz_var:
                    if sahne_oncelikli:
                        sebepler = []
                        if kucuk_yuz_korumasi:
                            sebepler.append(f"Küçük Yüz {rep_fw}x{rep_fh}px")
                        if yan_profil_korumasi:
                            sebepler.append(f"Yan Profil yaw={rep_yaw:.2f}")
                        if sahne_baskin_korumasi:
                            sebepler.append(f"Sahne Baskın %{rep_area_ratio*100:.2f}")
                        sebep_str = ", ".join(sebepler)
                        if anatomi_vucut_el_var:
                            if dis_ai_aktif:
                                nihai_skor = (
                                    0.20 * yuz_skoru
                                    + 0.40 * etkin_sahne_skoru
                                    + 0.30 * ort_ai_dis
                                    + 0.10 * anatomi_skoru
                                )
                                formul_metin = (
                                    f"`Nihai ({sebep_str}) = 0.20×Yüz(%{yuz_skoru*100:.1f}) "
                                    f"+ 0.40×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) + 0.30×DışViT(%{ort_ai_dis*100:.1f}) "
                                    f"+ 0.10×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag = (
                                    "%20 Ağırlık (Sahne Önc.)",
                                    f"%40 ({sahne_katman_etiket})",
                                    "%30 Ağırlık",
                                )
                            else:
                                nihai_skor = (
                                    0.20 * yuz_skoru + 0.70 * etkin_sahne_skoru + 0.10 * anatomi_skoru
                                )
                                formul_metin = (
                                    f"`Nihai ({sebep_str}) = 0.20×Yüz(%{yuz_skoru*100:.1f}) "
                                    f"+ 0.70×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) + 0.10×Anatomi(%{anatomi_skoru*100:.1f}) "
                                    f"= %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag = (
                                    "%20 Ağırlık (Sahne Önc.)",
                                    f"%70 ({sahne_katman_etiket})",
                                    "Pasif (%0)",
                                )
                        else:
                            if dis_ai_aktif:
                                nihai_skor = (
                                    0.20 * yuz_skoru + 0.45 * etkin_sahne_skoru + 0.35 * ort_ai_dis
                                )
                                formul_metin = (
                                    f"`Nihai ({sebep_str}) = 0.20×Yüz(%{yuz_skoru*100:.1f}) "
                                    f"+ 0.45×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) + 0.35×DışViT(%{ort_ai_dis*100:.1f}) "
                                    f"= %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag = (
                                    "%20 Ağırlık (Sahne Önc.)",
                                    f"%45 ({sahne_katman_etiket})",
                                    "%35 Ağırlık",
                                )
                            else:
                                nihai_skor = 0.25 * yuz_skoru + 0.75 * etkin_sahne_skoru
                                formul_metin = (
                                    f"`Nihai ({sebep_str}) = 0.25×Yüz(%{yuz_skoru*100:.1f}) "
                                    f"+ 0.75×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag = (
                                    "%25 Ağırlık (Sahne Önc.)",
                                    f"%75 ({sahne_katman_etiket})",
                                    "Pasif (%0)",
                                )
                    elif anatomi_vucut_el_var:
                        nihai_skor = (
                            0.60 * yuz_skoru + 0.25 * etkin_sahne_skoru + 0.15 * anatomi_skoru
                        )
                        formul_metin = (
                            f"`Nihai = 0.60×Yüz(%{yuz_skoru*100:.1f}) + 0.25×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) "
                            f"+ 0.15×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                        )
                        yuz_ag, sahne_ag, dis_ag, ana_ag = "%60 Ağırlık", f"%25 ({sahne_katman_etiket})", "Pasif (%0)", "%15 Ağırlık"
                    elif not arka_plan_yama_var:
                        # Yakin yuz kirpimi (arka plan yok): yuz uzmani baskin kalir (Face-Swap korunur)
                        nihai_skor = 0.72 * yuz_skoru + 0.28 * etkin_sahne_skoru
                        formul_metin = (
                            f"`Nihai = 0.72×Yüz(%{yuz_skoru*100:.1f}) + 0.28×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) "
                            f"= %{nihai_skor*100:.1f}`"
                        )
                        yuz_ag, sahne_ag, dis_ag = "%72 Ağırlık", f"%28 ({sahne_katman_etiket})", "Pasif (%0)"
                    else:
                        nihai_skor = 0.65 * yuz_skoru + 0.35 * etkin_sahne_skoru
                        formul_metin = (
                            f"`Nihai = 0.65×Yüz(%{yuz_skoru*100:.1f}) + 0.35×{sahne_katman_etiket}(%{etkin_sahne_skoru*100:.1f}) "
                            f"= %{nihai_skor*100:.1f}`"
                        )
                        yuz_ag, sahne_ag, dis_ag = "%65 Ağırlık", f"%35 ({sahne_katman_etiket})", "Pasif (%0)"
                else:
                    if sahne_hibrit_aktif:
                        if anatomi_vucut_el_var:
                            if dis_ai_aktif:
                                nihai_skor = (
                                    0.55 * sahne_hibrit_skoru
                                    + 0.35 * ort_ai_dis
                                    + 0.10 * anatomi_skoru
                                )
                                formul_metin = (
                                    f"`Nihai (Yüzsüz • SahneHibritAg) = 0.55×SahneHibritAg(%{sahne_hibrit_skoru*100:.1f}) "
                                    f"+ 0.35×DışViT(%{ort_ai_dis*100:.1f}) + 0.10×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag, ana_ag = (
                                    "%0 Ağırlık",
                                    "%55 (SahneHibritAg)",
                                    "%35 Ağırlık",
                                    "%10 Ağırlık",
                                )
                            else:
                                nihai_skor = 0.90 * sahne_hibrit_skoru + 0.10 * anatomi_skoru
                                formul_metin = (
                                    f"`Nihai (Yüzsüz • SahneHibritAg) = 0.90×SahneHibritAg(%{sahne_hibrit_skoru*100:.1f}) "
                                    f"+ 0.10×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag, ana_ag = (
                                    "%0 Ağırlık",
                                    "%90 (SahneHibritAg)",
                                    "Çevrimdışı (%0)",
                                    "%10 Ağırlık",
                                )
                        else:
                            if dis_ai_aktif:
                                nihai_skor = 0.60 * sahne_hibrit_skoru + 0.40 * ort_ai_dis
                                formul_metin = (
                                    f"`Nihai (Yüzsüz • SahneHibritAg) = 0.60×SahneHibritAg(%{sahne_hibrit_skoru*100:.1f}) "
                                    f"+ 0.40×DışViT(%{ort_ai_dis*100:.1f}) = %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag, ana_ag = (
                                    "%0 Ağırlık",
                                    "%60 (SahneHibritAg)",
                                    "%40 Ağırlık",
                                    "%0 (Pasif)",
                                )
                            else:
                                nihai_skor = 1.00 * sahne_hibrit_skoru
                                formul_metin = (
                                    f"`Nihai (Yüzsüz • SahneHibritAg) = 1.00×SahneHibritAg(%{sahne_hibrit_skoru*100:.1f}) "
                                    f"= %{nihai_skor*100:.1f}`"
                                )
                                yuz_ag, sahne_ag, dis_ag, ana_ag = (
                                    "%0 Ağırlık",
                                    "%100 (SahneHibritAg)",
                                    "Çevrimdışı (%0)",
                                    "%0 (Pasif)",
                                )
                    elif anatomi_vucut_el_var:
                        if dis_ai_aktif:
                            nihai_skor = (
                                0.70 * tam_gorsel_skoru + 0.20 * ort_ai_dis + 0.10 * anatomi_skoru
                            )
                            formul_metin = (
                                f"`Nihai (Yüzsüz) = 0.70×Sahne(%{tam_gorsel_skoru*100:.1f}) "
                                f"+ 0.20×DışViT(%{ort_ai_dis*100:.1f}) + 0.10×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                            )
                            yuz_ag, sahne_ag, dis_ag = (
                                "%0 Ağırlık",
                                "%70 Ağırlık (Yüzsüz)",
                                "%20 Ağırlık (Yüzsüz)",
                            )
                        else:
                            nihai_skor = 0.90 * tam_gorsel_skoru + 0.10 * anatomi_skoru
                            formul_metin = (
                                f"`Nihai (Yüzsüz) = 0.90×Sahne(%{tam_gorsel_skoru*100:.1f}) "
                                f"+ 0.10×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                            )
                            yuz_ag, sahne_ag, dis_ag = (
                                "%0 Ağırlık",
                                "%90 Ağırlık (Yüzsüz)",
                                "Çevrimdışı (%0)",
                            )
                    else:
                        if dis_ai_aktif:
                            nihai_skor = 0.75 * tam_gorsel_skoru + 0.25 * ort_ai_dis
                            formul_metin = (
                                f"`Nihai (Yüzsüz) = 0.75×Sahne(%{tam_gorsel_skoru*100:.1f}) "
                                f"+ 0.25×DışViT(%{ort_ai_dis*100:.1f}) = %{nihai_skor*100:.1f}`"
                            )
                            yuz_ag, sahne_ag, dis_ag = (
                                "%0 Ağırlık",
                                "%75 Ağırlık (Yüzsüz)",
                                "%25 Ağırlık (Yüzsüz)",
                            )
                        else:
                            nihai_skor = 1.00 * tam_gorsel_skoru
                            formul_metin = (
                                f"`Nihai (Yüzsüz) = 1.00×Sahne(%{tam_gorsel_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                            )
                            yuz_ag, sahne_ag, dis_ag = (
                                "%0 Ağırlık",
                                "%100 Ağırlık (Yüzsüz)",
                                "Çevrimdışı (%0)",
                            )

                ms_cekirdek_toplam = (
                    ms_yunet
                    + ms_4model_toplam
                    + ms_hibrit_v2_toplam
                    + ms_tam_gorsel
                    + ms_sahne_hibrit
                    + ms_mediapipe
                    + ms_ai_dis
                )
                # 5) GEMINI 2x2 MULTİMODAL GÖRSEL & ARKA PLAN ADLİ İNCELEME (0 MB yerel RAM)
                if "gemini_gorsel_cache" not in st.session_state:
                    st.session_state["gemini_gorsel_cache"] = {}
                if veri_hash not in st.session_state["gemini_gorsel_cache"]:
                    hedef_g_kare = tam_kareler[0] if tam_kareler else None
                    st.session_state["gemini_gorsel_cache"][veri_hash] = (
                        gemini_gorsel_adli_analiz(
                            hedef_g_kare,
                            face_boxes=ilk_kare_yuz_kutulari,
                            bg_patches=ilk_kare_bg_yamalar,
                        )
                        if hedef_g_kare is not None
                        else None
                    )
                gemini_gorsel = st.session_state["gemini_gorsel_cache"].get(veri_hash)
                gemini_gorsel_aktif = gemini_gorsel is not None
                gemini_gorsel_skor = float(gemini_gorsel["prob"]) if gemini_gorsel_aktif else 0.0

                video_hibrit = _video_hibrit_manipulasyon_hesapla(frame_risks_pct, is_video)
                anatomi_kismi_manipulasyon = bool(
                    anatomi_vucut_el_var
                    and (anatomi_skoru >= 0.55)
                    and (not video_hibrit["is_hybrid"])
                    and (nihai_skor < 0.50)
                )
                sahne_yuksek_anomali = False
                gemini_ood_tetiklendi = bool(
                    gemini_gorsel_aktif
                    and (gemini_gorsel_skor >= 0.60)
                    and (not video_hibrit["is_hybrid"])
                    and (not anatomi_kismi_manipulasyon)
                    and (nihai_skor < 0.50)
                )
                gemini_supheli = bool(
                    gemini_gorsel_aktif
                    and (0.40 <= gemini_gorsel_skor < 0.60)
                    and (not video_hibrit["is_hybrid"])
                    and (not anatomi_kismi_manipulasyon)
                    and (not sahne_yuksek_anomali)
                    and (nihai_skor < 0.50)
                )
                baz_skor = nihai_skor
                if anatomi_kismi_manipulasyon:
                    baz_skor = nihai_skor
                    if gemini_gorsel_aktif and gemini_gorsel_skor >= 0.55:
                        nihai_skor = float(
                            np.clip(
                                max(baz_skor, 0.20 * baz_skor + 0.50 * anatomi_skoru + 0.30 * gemini_gorsel_skor),
                                0.0,
                                1.0,
                            )
                        )
                        formul_metin = (
                            f"`Adaptif Bölgesel Füzyon = 0.20×Temel(%{baz_skor*100:.1f}) "
                            f"+ 0.50×Anatomi(%{anatomi_skoru*100:.1f}) + 0.30×GeminiGörsel(%{gemini_gorsel_skor*100:.1f}) = %{nihai_skor*100:.1f}`"
                        )
                    else:
                        nihai_skor = float(
                            np.clip(max(baz_skor, 0.30 * baz_skor + 0.70 * anatomi_skoru), 0.0, 1.0)
                        )
                        formul_metin = (
                            f"`Adaptif Bölgesel Füzyon = 0.30×Temel(%{baz_skor*100:.1f}) "
                            f"+ 0.70×Anatomi(%{anatomi_skoru*100:.1f}) = %{nihai_skor*100:.1f}`"
                        )
                elif gemini_ood_tetiklendi:
                    baz_skor = nihai_skor
                    nihai_skor = float(
                        np.clip(max(baz_skor, 0.20 * baz_skor + 0.80 * gemini_gorsel_skor), 0.0, 1.0)
                    )
                    formul_metin = (
                        f"`Adaptif Difüzyon Füzyonu = 0.20×Temel(%{baz_skor*100:.1f}) "
                        f"+ 0.80×GeminiGörsel(%{gemini_gorsel_skor*100:.1f}) = %{nihai_skor*100:.1f}`"
                    )
                elif sahne_yuksek_anomali:
                    baz_skor = nihai_skor
                    nihai_skor = float(
                        np.clip(max(baz_skor, 0.25 * baz_skor + 0.75 * etkin_arka_plan_zirve), 0.0, 1.0)
                    )
                    formul_metin = (
                        f"`Adaptif Arka Plan Füzyonu = 0.25×Temel(%{baz_skor*100:.1f}) "
                        f"+ 0.75×ArkaPlanZirve(%{etkin_arka_plan_zirve*100:.1f}) = %{nihai_skor*100:.1f}`"
                    )
                elif gemini_supheli:
                    baz_skor = nihai_skor
                    nihai_skor = float(
                        np.clip(max(baz_skor, 0.45 * baz_skor + 0.55 * gemini_gorsel_skor), 0.0, 1.0)
                    )
                    formul_metin = (
                        f"`Adaptif Sınır-Bölge Füzyonu = 0.45×Temel(%{baz_skor*100:.1f}) "
                        f"+ 0.55×GeminiGörsel(%{gemini_gorsel_skor*100:.1f}) = %{nihai_skor*100:.1f}`"
                    )
                hibrit_manipulasyon = bool(video_hibrit["is_hybrid"] or anatomi_kismi_manipulasyon)
                sahte_mi = bool(hibrit_manipulasyon or (nihai_skor >= 0.50))

                # GEMINI AI / YEREL AKADEMİK JÜRİ YORUMU (Oturum hash önbellekli)
                if "uzman_yorum_cache" not in st.session_state:
                    st.session_state["uzman_yorum_cache"] = {}
                if veri_hash not in st.session_state["uzman_yorum_cache"]:
                    st.session_state["uzman_yorum_cache"][veri_hash] = gemini_uzman_yorumu_uret(
                        {
                            "is_video": is_video,
                            "total_frames_scanned": len(kare_kayitlari),
                            "is_fake": sahte_mi,
                            "is_hybrid_video": bool(video_hibrit["is_hybrid"]),
                            "is_anatomy_hybrid": anatomi_kismi_manipulasyon,
                            "video_telemetry": video_hibrit,
                            "risk_score_pct": round(nihai_skor * 100.0, 1),
                            "has_face": yuz_var,
                            "c23_pct": round(ort_c23 * 100.0, 1),
                            "c40_pct": round(ort_c40 * 100.0, 1),
                            "ai_q95_pct": round(ort_ai95 * 100.0, 1),
                            "ai_q40_pct": round(ort_ai40 * 100.0, 1),
                            "face_hybrid_v2_active": yuz_var and hibrit_v2_aktif,
                            "v2_c23_pct": round(ort_v2_c23 * 100.0, 1),
                            "v2_c40_pct": round(ort_v2_c40 * 100.0, 1),
                            "v2_gate_srm_rgb_pct": round(ort_v2_gate_srm * 100.0, 1),
                            "v2_gate_fft_pct": round(ort_v2_gate_fft * 100.0, 1),
                            "v2_temp_avg": round(0.5 * (v2_temp_c23 + v2_temp_c40), 3),
                            "external_vit_active": dis_ai_aktif,
                            "external_vit_pct": round(ort_ai_dis * 100.0, 1),
                            "gemini_visual_active": gemini_gorsel_aktif,
                            "gemini_visual_pct": round(gemini_gorsel_skor * 100.0, 1),
                            "gemini_visual_findings": (gemini_gorsel.get("bulgular") or []) if gemini_gorsel_aktif else [],
                            "scene_score_pct": round(etkin_sahne_skoru * 100.0, 1),
                            "scene_hybrid_active": sahne_hibrit_aktif,
                            "scene_hybrid_pct": round(sahne_hibrit_skoru * 100.0, 1),
                            "scene_hybrid_ms": round(ms_sahne_hibrit, 2),
                            "gate_srm_rgb_pct": round(ort_gate_srm_rgb * 100.0, 1),
                            "gate_signal_pct": round(ort_gate_sinyal * 100.0, 1),
                            "anatomy_detected": anatomi_vucut_el_var,
                            "fft_hf_pct": round(ort_tam_yf, 1),
                            "ela_mean": round(ort_tam_ela, 2),
                            "anatomy_score_pct": round(anatomi_skoru * 100.0, 1),
                        }
                    )
                uzman_yorum = st.session_state["uzman_yorum_cache"][veri_hash]

                # KVKK Uyumlu Anonim Canlı Sergi Kaydı
                if "kaydedilen_hashler" not in st.session_state:
                    st.session_state["kaydedilen_hashler"] = set()
                if veri_hash not in st.session_state["kaydedilen_hashler"]:
                    try:
                        analiz_kaydi_ekle(
                            gorsel_turu="Yüzlü" if yuz_var else "Yüzsüz",
                            yuz_skoru=yuz_skoru,
                            tam_gorsel_skoru=etkin_sahne_skoru,
                            anatomi_skoru=anatomi_skoru,
                            nihai_skor=nihai_skor,
                            nihai_karar=(
                                "Kısmi / Hibrit Manipülasyon"
                                if hibrit_manipulasyon
                                else ("Sahte / AI Şüphesi (≥%50)" if sahte_mi else "Düşük İz (<%50)")
                            ),
                            islem_suresi_ms=ms_cekirdek_toplam,
                        )
                        st.session_state["kaydedilen_hashler"].add(veri_hash)
                    except Exception:
                        pass
                gc.collect()
                analiz_durum.update(
                    label="✅ Çok ölçekli adli analiz tamamlandı.",
                    state="complete",
                    expanded=False,
                )

            # --- 1) EN TEPE: TEK BAKIŞTA NİHAİ SONUÇ KARTI (3 DURUMLU: GERÇEK / KISMİ HİBRİT / SAHTE) ---
            tespit_edilen_bolge = anatomi_manipule_bolge or (
                str(gemini_gorsel.get("manipule_bolge") or "").strip() if gemini_gorsel_aktif else ""
            )
            if anatomi_kismi_manipulasyon:
                v_banner_cls = "verdict-hybrid"
                bolge_etiket = tespit_edilen_bolge or "Üst Gövde / Göğüs"
                v_baslik_txt = f"⚠️ KISMİ / BÖLGESEL ANATOMİK MANİPÜLASYON ({bolge_etiket.upper()})"
                v_alt_txt = (
                    f"Yüz ve arka plan katmanları doğal görünse de '{bolge_etiket}' bölgesinde yüksek oran ve "
                    f"doku anomalisi (%{anatomi_skoru*100:.1f}) saptandı; bu bölgede yapay zekâ ile büyütme veya "
                    f"bölgesel düzenleme (inpainting) şüphesi bulunmaktadır."
                )
                guven_yuzde = anatomi_skoru * 100.0
                v_stat_lbl = "Anatomik Anomali"
            elif hibrit_manipulasyon:
                v_banner_cls = "verdict-hybrid"
                v_baslik_txt = "⚠️ KISMİ / HİBRİT MANİPÜLASYON TESPİT EDİLDİ"
                v_alt_txt = (
                    "Bu videodaki ana görseller gerçek kamera kaydı profili göstermektedir; ancak belirli karelerde "
                    "yapay zekâ ile birleştirme, hareketlendirme veya geçiş manipülasyonu izi tespit edilmiştir."
                )
                guven_yuzde = float(video_hibrit["max_risk_pct"])
                v_stat_lbl = "Zirve Kare Riski"
            elif sahte_mi:
                v_banner_cls = "verdict-fake"
                v_baslik_txt = (
                    f"🚨 SONUÇ: YAPAY ZEKÂ / DEEPFAKE İZİ ({tespit_edilen_bolge.upper()})"
                    if tespit_edilen_bolge
                    else "🚨 SONUÇ: YAPAY ZEKÂ / DEEPFAKE İZİ TESPİT EDİLDİ"
                )
                v_alt_txt = (
                    f"Özellikle '{tespit_edilen_bolge}' bölgesinde yapay zekâ üretimi, oran büyütme veya deepfake izleri belirlendi."
                    if tespit_edilen_bolge
                    else "Modellerimiz bu görüntüde yapay zekâ üretimi veya yüz değiştirme (deepfake) izleri belirledi."
                )
                guven_yuzde = nihai_skor * 100.0
                v_stat_lbl = "Sahtelik Olasılığı"
            elif gemini_supheli:
                v_banner_cls = "verdict-hybrid"
                v_baslik_txt = "⚠️ SONUÇ: ŞÜPHELİ / SINIR BÖLGE (AI Filtre veya Yeni Nesil Difüzyon Olasılığı)"
                v_alt_txt = (
                    f"Yerel modeller düşük risk (%{baz_skor*100:.1f}) verse de Gemini görsel adli incelemesi "
                    f"şüpheli yapay zekâ / filtre izleri (%{gemini_gorsel_skor*100:.1f}) tespit etti"
                    + (f" (Odak bölge: {tespit_edilen_bolge})" if tespit_edilen_bolge else "")
                    + "; görüntünün manuel olarak incelenmesi önerilir."
                )
                guven_yuzde = nihai_skor * 100.0
                v_stat_lbl = "Birleşik Şüphe Skoru"
            else:
                v_banner_cls = "verdict-real"
                v_baslik_txt = "✅ SONUÇ: BU GÖRÜNTÜ GERÇEK (Doğal Kamera Kaydı)"
                v_alt_txt = "Modellerimiz bu görüntüde yapay zekâ üretimi veya yüz değiştirme (deepfake) izine rastlamadı."
                guven_yuzde = (1.0 - nihai_skor) * 100.0
                v_stat_lbl = "Gerçeklik Güveni"

            st.markdown(
                f"""
                <div class="verdict-banner {v_banner_cls}">
                  <div>
                    <div class="verdict-kicker">ANALİZ SONUCU • {html_lib.escape(kaynak_etiket)}</div>
                    <div class="verdict-headline">{v_baslik_txt}</div>
                    <div class="verdict-sub">
                      {v_alt_txt}
                      (Birleşik Risk: <b>%{nihai_skor*100:.1f}</b> &nbsp;|&nbsp; Süre: <b>{ms_cekirdek_toplam:.1f} ms/kare</b>)
                    </div>
                  </div>
                  <div class="verdict-stat">
                    <div class="verdict-stat-val">%{guven_yuzde:.1f}</div>
                    <div class="verdict-stat-lbl">{v_stat_lbl}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if low_res_uyari:
                st.warning(f"⚠️ {low_res_uyari}")
            if profil_uyari:
                st.warning(f"📐 {profil_uyari}")
            if sahne_baskin_uyari:
                st.warning(f"🏞️ {sahne_baskin_uyari}")
            if kalabalik_not:
                st.info(f"👥 {kalabalik_not}")

            # --- 2) AI UZMAN / TÜBİTAK JÜRİ YORUMU KARTI ---
            ec_is_gemini = uzman_yorum.get("source") == "gemini"
            ec_badge_cls = "pill-gemini" if ec_is_gemini else "pill-neutral"
            ec_badge_txt = (
                f"✨ {uzman_yorum.get('source_badge', 'Gemini AI Studio — Canlı Analiz')}"
                if ec_is_gemini
                else f"📘 {uzman_yorum.get('source_badge', 'Yerel Akademik Sentez')}"
            )
            st.markdown(
                f"""
                <div class="expert-card">
                  <div class="expert-head">
                    <div class="expert-title">🧠 TÜBİTAK Jüri &amp; AI Uzman Yorumu</div>
                    <div class="expert-badges">
                      <span class="pill-tag {ec_badge_cls}">{html_lib.escape(ec_badge_txt)}</span>
                      <span class="pill-tag pill-neutral">{float(uzman_yorum.get('ms', 0.0)):.0f} ms</span>
                    </div>
                  </div>
                  <p class="expert-body">{html_lib.escape(str(uzman_yorum.get('text', '')))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Kare seçici (video ise)
            sec_tam = 0
            if len(tam_kareler) > 1:
                sec_tam = (
                    st.slider(
                        "🎬 Video Kare Gezgini (%0–%100 Eşit Aralıklı Tarama — İncelenecek Kare)",
                        1,
                        len(tam_kareler),
                        1,
                    )
                    - 1
                )

            # --- 3) İNTERAKTİF GRAFİKLER PANELİ (GAUGE + MODEL BAR + VİDEO ZAMAN ÇİZELGESİ) ---
            g_left, g_right = st.columns([0.92, 1.48], gap="medium")
            with g_left:
                g_pill_cls = "pill-hybrid" if hibrit_manipulasyon else ("pill-fake" if sahte_mi else "pill-clean")
                g_pill_txt = (
                    "Kısmi / Hibrit Manipülasyon"
                    if hibrit_manipulasyon
                    else ("Yüksek Risk (≥%50)" if sahte_mi else "Düşük Risk (<%50)")
                )
                gauge_svg_html = risk_gauge_svg(
                    nihai_skor * 100.0, sahte_mi, light_mode=False, is_hybrid=hibrit_manipulasyon
                )
                st.markdown(
                    f'<div class="chart-card">'
                    f'<div class="chart-head"><div>'
                    f'<div class="chart-title">🎯 Birleşik Risk Göstergesi</div>'
                    f'<div class="chart-sub">Kalibre çok ölçekli karar skoru (%50 eşiği)</div>'
                    f'</div><span class="pill-tag {g_pill_cls}">{g_pill_txt}</span></div>'
                    f'{gauge_svg_html}</div>',
                    unsafe_allow_html=True,
                )
            with g_right:
                dis_ek = " + Dış ViT" if dis_ai_aktif else ""
                if (not yuz_var) and sahne_hibrit_aktif:
                    chart_sub_txt = f"Özgün SahneHibritAg (Yüzsüz Arka Plan){dis_ek}"
                elif yuz_var and hibrit_v2_aktif:
                    sh_ek = " + SahneHibritAg" if sahne_hibrit_aktif else ""
                    chart_sub_txt = f"Özgün CiftDalliHibritAgV2 (SRM+IBN + 2B FFT) + 4 MobileNetV3{sh_ek}{dis_ek}"
                else:
                    chart_sub_txt = f"4 MobileNetV3-Small Çekirdek Modeli{dis_ek}"
                st.markdown(
                    f"""
                    <div class="chart-card">
                      <div class="chart-head">
                        <div>
                          <div class="chart-title">📊 Model Karşılaştırma Grafiği</div>
                          <div class="chart-sub">{chart_sub_txt}</div>
                        </div>
                        <span class="pill-tag pill-neutral">Eşik: %50</span>
                      </div>
                      {model_bar_chart_html(
                          yuz_var,
                          ort_c23,
                          ort_c40,
                          ort_ai95,
                          ort_ai40,
                          dis_ai_aktif,
                          ort_ai_dis,
                          light_mode=False,
                          sahne_hibrit_aktif=sahne_hibrit_aktif,
                          sahne_hibrit_skoru=sahne_hibrit_skoru,
                          gate_srm_rgb=ort_gate_srm_rgb,
                          gate_sinyal=ort_gate_sinyal,
                          ms_sahne_hibrit=ms_sahne_hibrit,
                          hibrit_v2_aktif=hibrit_v2_aktif,
                          ort_v2_c23=ort_v2_c23,
                          ort_v2_c40=ort_v2_c40,
                          v2_gate_srm=ort_v2_gate_srm,
                          v2_gate_fft=ort_v2_gate_fft,
                          v2_temp_c23=v2_temp_c23,
                          v2_temp_c40=v2_temp_c40,
                      )}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if len(frame_risks_pct) > 1:
                st.markdown(
                    f"""
                    <div class="chart-card">
                      <div class="chart-head">
                        <div>
                          <div class="chart-title">📈 Video Kare Risk Zaman Çizelgesi (%0–%100 Tarama)</div>
                          <div class="chart-sub">Seçili kare (K{sec_tam+1}) mavi dikey çizgi ile vurgulanır</div>
                        </div>
                        <span class="pill-tag pill-neutral">
                          Min: %{min(frame_risks_pct):.1f} • Ort: %{np.mean(frame_risks_pct):.1f} • Maks: %{max(frame_risks_pct):.1f} • ΔRisk Ort: {video_hibrit['delta_risk_ort']:.1f} / Maks: {video_hibrit['delta_risk_maks']:.1f}
                        </span>
                      </div>
                      {video_timeline_svg(frame_risks_pct, selected_idx=sec_tam, light_mode=False)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Aktif kare analiz verileri
            t_analiz = tam_analizler[sec_tam]
            a_analiz = anatomi_analizler[sec_tam]
            aktif_kare_yuzler = kare_yuz_detaylar[sec_tam] if sec_tam < len(kare_yuz_detaylar) else []
            sec_yuz_detay = aktif_kare_yuzler[0] if aktif_kare_yuzler else None
            aktif_yuz_bgr = sec_yuz_detay["bgr"] if sec_yuz_detay is not None else None
            if aktif_yuz_bgr is None and yuz_var:
                for kd in kare_yuz_detaylar:
                    if kd:
                        aktif_kare_yuzler = kd
                        sec_yuz_detay = kd[0]
                        aktif_yuz_bgr = sec_yuz_detay["bgr"]
                        break

            # --- 4) ANA EKRAN: 4 ÇEKİRDEK MODEL + GRAD-CAM (ÇOKLU YÜZ SEÇİCİLİ) ---
            if yuz_var and aktif_yuz_bgr is not None:
                st.subheader("Ana Modellerimiz: Yüz Analizi ve Odak Haritaları (Grad-CAM)")

                if len(aktif_kare_yuzler) > 1:
                    st.caption(
                        f"👥 Bu karede **{len(aktif_kare_yuzler)} doğrulanmış insan yüzü** ayrı ayrı analiz edildi. "
                        "Aşağıdan bir yüz seçerek o yüzün 4 model skorunu ve Grad-CAM odak haritasını inceleyebilirsiniz:"
                    )
                    f_cols = st.columns(len(aktif_kare_yuzler), gap="small")
                    for fi, fy in enumerate(aktif_kare_yuzler):
                        with f_cols[fi]:
                            f_sc_pct = fy["combined_score"] * 100.0
                            gorsel(
                                cv2.cvtColor(fy["bgr"], cv2.COLOR_BGR2RGB),
                                caption=f"Yüz #{fy['face_idx']} | %{f_sc_pct:.1f} ({fy['face_w']}×{fy['face_h']}px)",
                            )
                    sec_yuz_no = st.radio(
                        "Grad-CAM incelemesi için yüz seçin:",
                        options=list(range(len(aktif_kare_yuzler))),
                        format_func=lambda i: (
                            f"Yüz #{aktif_kare_yuzler[i]['face_idx']} "
                            f"(Risk: %{aktif_kare_yuzler[i]['combined_score']*100:.1f} | "
                            f"{aktif_kare_yuzler[i]['face_w']}×{aktif_kare_yuzler[i]['face_h']}px)"
                        ),
                        horizontal=True,
                        key=f"multi_face_radio_{sec_tam}",
                    )
                    sec_yuz_detay = aktif_kare_yuzler[sec_yuz_no]
                    aktif_yuz_bgr = sec_yuz_detay["bgr"]

                cols = st.columns(5, gap="small")
                with cols[0]:
                    st.markdown("**Tespit Edilen Yüz**")
                    gorsel(
                        cv2.cvtColor(aktif_yuz_bgr, cv2.COLOR_BGR2RGB),
                        caption=(
                            f"Yüz #{sec_yuz_detay['face_idx']}/{len(aktif_kare_yuzler)} "
                            f"({sec_yuz_detay['face_w']}×{sec_yuz_detay['face_h']}px | yaw={sec_yuz_detay['yaw_ratio']:.2f})"
                        ),
                    )

                model_kartlari = [
                    (cols[1], "c23", "1. Katman: c23 (Face-Swap)", "Yüz Değiştirme İzi"),
                    (cols[2], "c40", "1. Katman: c40 (Face-Swap)", "Yüz Değiştirme İzi"),
                    (cols[3], "ai_q95", "2. Katman: ai_q95 (AI Yüz)", "Sıfırdan AI İzi"),
                    (cols[4], "ai_q40", "2. Katman: ai_q40 (AI Yüz)", "Sıfırdan AI İzi"),
                ]
                yuz_bytes_sec = np.ascontiguousarray(aktif_yuz_bgr).tobytes()
                gradcam_rgb_map: Dict[str, Tuple[np.ndarray, float]] = {}

                if hibrit_v2_aktif:
                    sec_hv2 = (
                        sec_yuz_detay.get("face_hybrid_v2")
                        if (sec_yuz_detay is not None and len(aktif_kare_yuzler) > 1)
                        else None
                    )
                    hv2_c23_g = float(sec_hv2["c23_prob"]) if sec_hv2 else ort_v2_c23
                    hv2_c40_g = float(sec_hv2["c40_prob"]) if sec_hv2 else ort_v2_c40
                    hv2_avg_g = 0.5 * (hv2_c23_g + hv2_c40_g)
                    hv2_gsrm_g = float(sec_hv2["gate_srm_rgb"]) if sec_hv2 else ort_v2_gate_srm
                    hv2_gfft_g = float(sec_hv2["gate_fft"]) if sec_hv2 else ort_v2_gate_fft
                    hv2_ms_g = float(sec_hv2["ms"]) if sec_hv2 else ms_hibrit_v2_toplam
                    hv2_fake_g = hv2_avg_g >= 0.50
                    st.markdown(
                        f"""
                        <div class="chart-card" style="border-color: rgba(56, 189, 248, 0.52);">
                          <div class="chart-head">
                            <div>
                              <div class="chart-title">🧬 Özgün CiftDalliHibritAgV2 (Yüz Uzmanı — SRM+IBN + 2B FFT + Kalibrasyon)</div>
                              <div class="chart-sub">%100 Sıfırdan Saf PyTorch Mimari (2,26 MB) • Sabit 5×5 SRM + IBN + Coordinate Attention &amp; Luma/Kroma 2B FFT Çapraz Kapılı Füzyon</div>
                            </div>
                            <span class="pill-tag {'pill-fake' if hv2_fake_g else 'pill-clean'}">
                              {'Manipülasyon / Deepfake İzi (≥%50)' if hv2_fake_g else 'Doğal Yüz Dokusu (<%50)'}
                            </span>
                          </div>
                          <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:10px;">
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">Hibrit v2 Birleşik Skor</div>
                              <div style="font-size:1.28rem;font-weight:800;color:{'#fca5a5' if hv2_fake_g else '#6ee7b7'};">%{hv2_avg_g*100:.1f} <span style="font-size:0.78rem;color:#94a3b8;font-weight:600;">(c23: %{hv2_c23_g*100:.1f} | c40: %{hv2_c40_g*100:.1f})</span></div>
                            </div>
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">Sıcaklık Kalibrasyonu &amp; Hız</div>
                              <div style="font-size:1.05rem;font-weight:800;color:#38bdf8;">T<sub>c23</sub>={v2_temp_c23:.2f} • T<sub>c40</sub>={v2_temp_c40:.2f} | {hv2_ms_g:.1f} ms</div>
                            </div>
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">Öğrenilen Çapraz Kapılar</div>
                              <div style="font-size:0.96rem;font-weight:800;color:#f8fafc;">SRM+RGB: %{hv2_gsrm_g*100:.1f} | 2B FFT: %{hv2_gfft_g*100:.1f}</div>
                            </div>
                          </div>
                          <div style="display:flex;width:100%;height:12px;border-radius:999px;overflow:hidden;background:#17233b;border:1px solid rgba(148,163,184,0.22);">
                            <div style="width:{hv2_gsrm_g*100:.1f}%;background:linear-gradient(90deg,#0284c7,#38bdf8);"></div>
                            <div style="width:{hv2_gfft_g*100:.1f}%;background:linear-gradient(90deg,#8b5cf6,#c084fc);"></div>
                          </div>
                          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.78rem;color:#cbd5e1;margin-top:6px;">
                            <span>🔵 Dal A — SRM Yüksek Geçiren Gürültü + IBN + CoordAtt: <b>%{hv2_gsrm_g*100:.1f}</b></span>
                            <span>🟣 Dal B — Luma/Kroma 2B FFT + Radyal/Azimutal Profil: <b>%{hv2_gfft_g*100:.1f}</b></span>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    hv2_gc_c1, hv2_gc_c2 = st.columns(2, gap="small")
                    ov_v2_23, ham_v2_23 = gradcam_onbellekli(yuz_bytes_sec, "v2_c23")
                    ov_v2_40, ham_v2_40 = gradcam_onbellekli(yuz_bytes_sec, "v2_c40")
                    gradcam_rgb_map["v2_c23"] = (ov_v2_23, ham_v2_23)
                    gradcam_rgb_map["v2_c40"] = (ov_v2_40, ham_v2_40)
                    with hv2_gc_c1:
                        gorsel(
                            ov_v2_23,
                            caption=f"Özgün Hibrit v2 (c23) Grad-CAM | P(sahte)=%{hv2_c23_g*100:.1f} (T={v2_temp_c23:.2f}) | ham_max={ham_v2_23:.2f}",
                        )
                    with hv2_gc_c2:
                        gorsel(
                            ov_v2_40,
                            caption=f"Özgün Hibrit v2 (c40) Grad-CAM | P(sahte)=%{hv2_c40_g*100:.1f} (T={v2_temp_c40:.2f}) | ham_max={ham_v2_40:.2f}",
                        )

                for col, k, baslik, iz_adi in model_kartlari:
                    with col:
                        st.markdown(f"**{baslik}**")
                        if len(aktif_kare_yuzler) > 1:
                            ort = float(sec_yuz_detay["face_scores"][k])
                            etiket = f"Yüz #{sec_yuz_detay['face_idx']}"
                        else:
                            ort = float(ort_map[k])
                            etiket = "video ort." if len(kareler) > 1 else "tek kare"
                        ms = float(np.median([r[1] for r in sonuc[k]]))
                        if ort >= 0.5:
                            durum_yazi, d_renk = f"{iz_adi} Var (≥0.5)", "inverse"
                        else:
                            durum_yazi, d_renk = f"{iz_adi} görülmedi (<0.5)", "off"
                        st.metric(
                            f"P(sahte) — {etiket}",
                            f"%{ort * 100:.1f}",
                            durum_yazi,
                            delta_color=d_renk,
                        )
                        ov, ham = gradcam_onbellekli(yuz_bytes_sec, k)
                        gradcam_rgb_map[k] = (ov, ham)
                        gorsel(
                            ov,
                            caption=f"Grad-CAM (sahte) | ham_max={ham:.2f}",
                        )
                        st.caption(f"İleri geçiş: **{ms:.1f} ms/kare**")
            else:
                gradcam_rgb_map = {}
                if sahne_hibrit_aktif:
                    sh_kare = sahne_hibrit_kareler[sec_tam] if sec_tam < len(sahne_hibrit_kareler) else None
                    sh_sc = float(sh_kare["prob"]) if sh_kare is not None else sahne_hibrit_skoru
                    sh_ms_g = float(sh_kare["ms"]) if sh_kare is not None else ms_sahne_hibrit
                    sh_gsrm = float(sh_kare["gate_srm_rgb"]) if sh_kare is not None else ort_gate_srm_rgb
                    sh_gsig = float(sh_kare["gate_sinyal"]) if sh_kare is not None else ort_gate_sinyal
                    sh_is_fake = sh_sc >= 0.50
                    st.info(
                        "ℹ️ Geçerli ön plan yüzü bulunamadı; karar yüz modelleri (ai_q95/ai_q40) dışarıda bırakılarak "
                        "doğrudan Özgün SahneHibritAg (SRM+RGB + 2B FFT/ELA Kapılı Dikkat Füzyonu) ve Dış Referans ViT üzerinden üretildi."
                    )
                    st.markdown(
                        f"""
                        <div class="chart-card" style="border-color: rgba(56, 189, 248, 0.45);">
                          <div class="chart-head">
                            <div>
                              <div class="chart-title">🏞️ Özgün SahneHibritAg (Yüzsüz Arka Plan Modeli)</div>
                              <div class="chart-sub">%100 Sıfırdan Saf PyTorch Mimari (3,17 MB) • Sabit 5×5 SRM + RGB &amp; 2B FFT + Q=90 ELA Kapılı Dikkat Füzyonu</div>
                            </div>
                            <span class="pill-tag {'pill-fake' if sh_is_fake else 'pill-clean'}">
                              {'Yapay Zekâ / Sentetik Sahne İzi (≥%50)' if sh_is_fake else 'Doğal Sahne / Gerçek (<%50)'}
                            </span>
                          </div>
                          <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:10px;">
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">SahneHibritAg Skoru</div>
                              <div style="font-size:1.35rem;font-weight:800;color:{'#fca5a5' if sh_is_fake else '#6ee7b7'};">%{sh_sc*100:.1f}</div>
                            </div>
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">Çıkarım Süresi</div>
                              <div style="font-size:1.35rem;font-weight:800;color:#38bdf8;">{sh_ms_g:.1f} ms</div>
                            </div>
                            <div style="background:rgba(7,11,20,0.52);border:1px solid #334155;border-radius:10px;padding:10px 12px;">
                              <div style="font-size:0.75rem;color:#94a3b8;font-weight:700;">Öğrenilen Dikkat Kapıları</div>
                              <div style="font-size:0.96rem;font-weight:800;color:#f8fafc;">SRM+RGB: %{sh_gsrm*100:.1f} | 2B FFT+ELA: %{sh_gsig*100:.1f}</div>
                            </div>
                          </div>
                          <div style="display:flex;width:100%;height:12px;border-radius:999px;overflow:hidden;background:#17233b;border:1px solid rgba(148,163,184,0.22);">
                            <div style="width:{sh_gsrm*100:.1f}%;background:linear-gradient(90deg,#0284c7,#38bdf8);"></div>
                            <div style="width:{sh_gsig*100:.1f}%;background:linear-gradient(90deg,#8b5cf6,#c084fc);"></div>
                          </div>
                          <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.78rem;color:#cbd5e1;margin-top:6px;">
                            <span>🔵 Dal A — SRM Gürültü + RGB Uzamsal Kapısı: <b>%{sh_gsrm*100:.1f}</b></span>
                            <span>🟣 Dal B — 2B FFT + Q=90 ELA Sinyal Kapısı: <b>%{sh_gsig*100:.1f}</b></span>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(
                        "ℹ️ Geçerli ön plan yüzü bulunamadı (cam yansıması / düşük kontrastlı arka plan detayı elendi); Tam Sahne + Dış ViT + 2B FFT + ELA üzerinden analiz yapıldı."
                    )

            # --- 5) GÖRSEL SİNYAL & XAI KARŞILAŞTIRMA PANELİ (SEKMELİ + YAN YANA) ---
            st.subheader("🔍 Görsel Sinyal & XAI Karşılaştırma Paneli (Grad-CAM, ELA Q=90, 2B FFT)")
            mag_t = t_analiz["log_mag"]
            mag_tn = (mag_t - mag_t.min()) / (mag_t.max() - mag_t.min() + 1e-8)
            fft_t_rgb = cv2.cvtColor(
                cv2.applyColorMap(np.uint8(255 * mag_tn), cv2.COLORMAP_INFERNO),
                cv2.COLOR_BGR2RGB,
            )
            ela_t_norm = np.clip(t_analiz["ela_harita"] / 12.0, 0.0, 1.0)
            ela_t_rgb = cv2.cvtColor(
                cv2.applyColorMap(np.uint8(255 * ela_t_norm), cv2.COLORMAP_HOT),
                cv2.COLOR_BGR2RGB,
            )

            sec_cmp_model = "v2_c23" if hibrit_v2_aktif else "c23"
            if yuz_var and gradcam_rgb_map:
                cmp_adaylar = (
                    ["v2_c23", "v2_c40", "c23", "c40", "ai_q95", "ai_q40"]
                    if hibrit_v2_aktif
                    else ["c23", "c40", "ai_q95", "ai_q40"]
                )
                en_yuksek_m = max(
                    cmp_adaylar,
                    key=lambda mk: float(ort_map.get(mk, 0.0)),
                )
                sec_cmp_model = st.selectbox(
                    "Karşılaştırma paneli Grad-CAM modeli:",
                    options=cmp_adaylar,
                    index=cmp_adaylar.index(en_yuksek_m),
                    key="cmp_gradcam_model",
                )
                cmp_gc_rgb, cmp_ham = gradcam_rgb_map[sec_cmp_model]
                cmp_gc_cap = f"Grad-CAM ({sec_cmp_model}) | ham_max={cmp_ham:.2f}"
            else:
                cmp_gc_rgb = cv2.cvtColor(t_analiz["tam_224"], cv2.COLOR_BGR2RGB)
                if sahne_hibrit_aktif:
                    sh_kare = sahne_hibrit_kareler[sec_tam] if sec_tam < len(sahne_hibrit_kareler) else None
                    sh_sc = float(sh_kare["prob"]) if sh_kare is not None else sahne_hibrit_skoru
                    sh_gsrm = float(sh_kare["gate_srm_rgb"]) if sh_kare is not None else ort_gate_srm_rgb
                    sh_gsig = float(sh_kare["gate_sinyal"]) if sh_kare is not None else ort_gate_sinyal
                    cmp_gc_cap = (
                        f"Özgün SahneHibritAg (Yüzsüz): %{sh_sc*100:.1f} | "
                        f"SRM+RGB: %{sh_gsrm*100:.1f} | 2B FFT+ELA: %{sh_gsig*100:.1f}"
                    )
                else:
                    cmp_gc_cap = f"Tam Sahne (Yüzsüz) | ai_q95=%{t_analiz['p_q95']*100:.1f}, ai_q40=%{t_analiz['p_q40']*100:.1f}"

            tab_side, tab_gc, tab_ela, tab_fft = st.tabs(
                [
                    "⏹️ Yan Yana Karşılaştırma",
                    "🔥 1. Grad-CAM Odak Haritası",
                    "🌡️ 2. ELA (Q=90 Sıkıştırma Farkı)",
                    "📡 3. 2B FFT Frekans Spektrumu",
                ]
            )
            with tab_side:
                sc1, sc2, sc3 = st.columns(3, gap="medium")
                with sc1:
                    st.markdown("**1. Grad-CAM / Sahne Odak Haritası**")
                    gorsel(cmp_gc_rgb, caption=cmp_gc_cap)
                with sc2:
                    st.markdown("**2. ELA (Q=90 Sıkıştırma Farkı)**")
                    gorsel(
                        ela_t_rgb,
                        caption=f"ELA Ort: {t_analiz['ela_ort']:.2f} | 8×8 Blok: {t_analiz['blok_orani']:.3f}",
                    )
                with sc3:
                    st.markdown("**3. 2B FFT Frekans Spektrumu**")
                    gorsel(
                        fft_t_rgb,
                        caption=f"Yüksek Frek (r≥40): %{t_analiz['yf_oran']:.1f} | Sahne Skoru: %{t_analiz['tam_gorsel_skoru']*100:.1f}",
                    )
            with tab_gc:
                gorsel(cmp_gc_rgb, caption=cmp_gc_cap)
                st.caption(
                    "Evrişimli son katman (`features[-1]`) aktivasyonlarının sahtelik kararına katkı yapan yüz bölgelerini ısı haritasıyla gösterir."
                )
            with tab_ela:
                gorsel(
                    ela_t_rgb,
                    caption=f"ELA Ortalama Fark (Q=90): {t_analiz['ela_ort']:.2f} | 8×8 Blok Oranı: {t_analiz['blok_orani']:.3f}",
                )
                st.caption(
                    "Görüntünün Q=90 kalitede yeniden JPEG kodlanmasıyla oluşan yerel hata seviyesi farklarını ve doku/ekleme sınırlarını ortaya çıkarır."
                )
            with tab_fft:
                gorsel(
                    fft_t_rgb,
                    caption=f"Yüksek Frekans Enerjisi (r≥40): %{t_analiz['yf_oran']:.1f} | 8×8 Blok: {t_analiz['blok_orani']:.3f}",
                )
                st.caption(
                    "2 Boyutlu Hızlı Fourier Dönüşümü log-genlik spektrumu; GAN/difüzyon yukarı örnekleme izlerini ve yüksek frekans enerji dağılımını gösterir."
                )

            # --- YAZDIRILABİLİR A4 HTML RAPOR İNDİRME BUTONU ---
            rapor_ek_not = " | ".join(
                p for p in (low_res_uyari, profil_uyari, sahne_baskin_uyari, kalabalik_not) if p
            )
            rapor_html = a4_rapor_html_uret(
                kaynak_ad=f"{kaynak_etiket} ({kalabalik_not})" if kalabalik_not else kaynak_etiket,
                nihai_skor=nihai_skor,
                yuz_var=yuz_var,
                is_video=is_video,
                kare_sayisi=len(kare_kayitlari),
                ort_c23=ort_c23,
                ort_c40=ort_c40,
                ort_ai95=ort_ai95,
                ort_ai40=ort_ai40,
                dis_ai_aktif=dis_ai_aktif,
                ort_ai_dis=ort_ai_dis,
                tam_gorsel_skoru=etkin_sahne_skoru,
                anatomi_skoru=anatomi_skoru,
                formul_metin=f"{formul_metin} | {rapor_ek_not}" if rapor_ek_not else formul_metin,
                ms_toplam=ms_cekirdek_toplam,
                uzman_yorum=uzman_yorum,
                frame_risks=frame_risks_pct,
                gradcam_uri=_rgb_to_data_uri(cmp_gc_rgb),
                ela_uri=_rgb_to_data_uri(ela_t_rgb),
                fft_uri=_rgb_to_data_uri(fft_t_rgb),
                anatomy_uri=_rgb_to_data_uri(a_analiz["cizim_rgb"]),
                sahne_hibrit_aktif=sahne_hibrit_aktif,
                sahne_hibrit_skoru=sahne_hibrit_skoru,
                gate_srm_rgb=ort_gate_srm_rgb,
                gate_sinyal=ort_gate_sinyal,
                ms_sahne_hibrit=ms_sahne_hibrit,
                hibrit_v2_aktif=hibrit_v2_aktif,
                ort_v2_c23=ort_v2_c23,
                ort_v2_c40=ort_v2_c40,
                v2_gate_srm=ort_v2_gate_srm,
                v2_gate_fft=ort_v2_gate_fft,
                v2_temp_c23=v2_temp_c23,
                v2_temp_c40=v2_temp_c40,
                hibrit_manipulasyon=hibrit_manipulasyon,
                anatomi_aktif=anatomi_vucut_el_var,
            )
            dl_col1, dl_col2 = st.columns([3, 1], gap="small")
            with dl_col1:
                st.caption(
                    "📄 A4 akademik jüri çıktısı için raporu indirip tarayıcıda açarak tek tıkla PDF olarak kaydedebilirsiniz."
                )
            with dl_col2:
                st.download_button(
                    label="📄 Raporu İndir (HTML / Yazdırılabilir A4)",
                    data=rapor_html.encode("utf-8"),
                    file_name=f"tubitak_2204a_rapor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                    mime="text/html",
                    use_container_width=True,
                )

            # --- 6) GELİŞMİŞ / DENEYSEL ANALİZ DETAYLARI (JÜRİ ÇEKMECESİ) ---
            st.divider()
            with st.expander(
                "🔬 Gelişmiş / Deneysel Analiz Detaylarını Göster (TÜBİTAK Jüri İncelemesi)",
                expanded=False,
            ):
                st.subheader(
                    "Çok Ölçekli Birleşik Karar Özeti (Ana Yüz Modelleri + Sahne + Dış ViT + Anatomi)"
                )
                mcols = st.columns(5, gap="small")
                with mcols[0]:
                    if yuz_var:
                        st.metric(
                            f"1. Kırpılmış Yüz ({yuz_ag})",
                            f"%{yuz_skoru * 100:.1f}",
                            "Yüksek İz (≥%50)" if yuz_skoru >= 0.5 else "Düşük İz (<%50)",
                            delta_color="inverse" if yuz_skoru >= 0.5 else "off",
                        )
                        hv2_ozet_txt = (
                            f" | Hibrit v2: %{ort_v2_birlesik*100:.1f} (T={0.5*(v2_temp_c23+v2_temp_c40):.2f})"
                            if hibrit_v2_aktif
                            else ""
                        )
                        st.caption(
                            f"Face-Swap: `c23` %{ort_c23*100:.1f}, `c40` %{ort_c40*100:.1f}{hv2_ozet_txt} | "
                            f"AI Yüz: `q95` %{ort_ai95*100:.1f}, `q40` %{ort_ai40*100:.1f}"
                        )
                    else:
                        st.metric(
                            f"1. Kırpılmış Yüz ({yuz_ag})",
                            "Yüz Yok",
                            "Yüz bulunamadı",
                            delta_color="off",
                        )
                        st.caption(
                            "Yüz tespit edilemediği için ağırlık Tam Görsel ve Dış ViT katmanlarına aktarıldı."
                            if dis_ai_aktif
                            else "Yüz tespit edilemediği için ağırlık Özgün SahneHibritAg ve yerel sahne katmanına aktarıldı."
                        )
                with mcols[1]:
                    if sahne_hibrit_aktif:
                        sahne_ag_temiz = sahne_ag.replace(" (SahneHibritAg)", " Ağırlık")
                        st.metric(
                            f"2. Özgün SahneHibritAg ({sahne_ag_temiz})",
                            f"%{sahne_hibrit_skoru * 100:.1f}",
                            "Yüksek İz (≥%50)" if sahne_hibrit_skoru >= 0.5 else "Doğal Sahne (<%50)",
                            delta_color="inverse" if sahne_hibrit_skoru >= 0.5 else "off",
                        )
                        st.caption(
                            f"Süre: {ms_sahne_hibrit:.1f} ms | Arka Plan Yama Maks: %{ort_arka_plan_max*100:.1f} | "
                            f"SRM+RGB: %{ort_gate_srm_rgb*100:.1f} | 2B FFT+ELA: %{ort_gate_sinyal*100:.1f} | ELA: {ort_tam_ela:.2f}"
                        )
                    else:
                        st.metric(
                            f"2. Tam Görsel / Sahne ({sahne_ag})",
                            f"%{tam_gorsel_skoru * 100:.1f}",
                            "Deneysel Demo Katmanı",
                            delta_color="off",
                        )
                        st.caption(
                            f"Sahne `ai_q95`: %{ort_tam_q95*100:.1f}, `ai_q40`: %{ort_tam_q40*100:.1f} | "
                            f"2B FFT YF: %{ort_tam_yf:.1f} | ELA: {ort_tam_ela:.2f}"
                        )
                with mcols[2]:
                    if gemini_gorsel_aktif:
                        st.metric(
                            "3. Gemini Görsel Adli (0 MB RAM)",
                            f"%{gemini_gorsel_skor * 100:.1f}",
                            "Yüksek AI İzi (≥%50)" if gemini_gorsel_skor >= 0.5 else "Doğal Görünüm (<%50)",
                            delta_color="inverse" if gemini_gorsel_skor >= 0.5 else "off",
                        )
                        g_bulgu_str = " • ".join(gemini_gorsel.get("bulgular") or [])[:120]
                        st.caption(
                            f"`{gemini_gorsel['model']}` ({gemini_gorsel['ms']:.0f} ms)"
                            + (f" | {g_bulgu_str}" if g_bulgu_str else "")
                        )
                    elif dis_ai_aktif:
                        st.metric(
                            f"3. Dış Referans Model ({dis_ag})",
                            f"%{ort_ai_dis * 100:.1f}",
                            "Yüksek AI İzi (≥%50)" if ort_ai_dis >= 0.5 else "Düşük İz (<%50)",
                            delta_color="inverse" if ort_ai_dis >= 0.5 else "off",
                        )
                        st.caption(f"`{GENEL_AI_MODEL}` ({ms_ai_dis:.1f} ms/kare)")
                    else:
                        st.metric(
                            "3. Görsel & Arka Plan Adli",
                            "Beklemede",
                            "API Yanıtı Yok",
                            delta_color="off",
                        )
                        vis_err = GEMINI_SON_HATA.get("vis_last")
                        if vis_err:
                            st.caption(f"2×2 Adli Kolaj tanı: `{vis_err}`")
                        else:
                            st.caption("Yerel çoklu-yama SahneHibritAg + yüz modelleriyle karar üretildi.")
                with mcols[3]:
                    if anatomi_vucut_el_var:
                        st.metric(
                            f"4. Anatomik Anomali ({ana_ag})",
                            f"%{anatomi_skoru * 100:.1f}",
                            "Yüksek Anomali (≥%50)" if anatomi_skoru >= 0.5 else "Aktif Gövde/El Oranı",
                            delta_color="inverse" if anatomi_skoru >= 0.5 else "off",
                        )
                        st.caption(
                            next(
                                (a["durum"] for a in anatomi_analizler if a.get("has_anatomy")),
                                anatomi_analizler[0]["durum"],
                            )
                        )
                    else:
                        st.metric(
                            f"4. Anatomik Anomali ({ana_ag})",
                            "%0.0",
                            "Tespit Yok (Pasif)",
                            delta_color="off",
                        )
                        st.caption("Geçerli gövde/el bulunamadı (%0 ağırlık)")
                with mcols[4]:
                    st.metric(
                        "5. Nihai Birleşik Karar Skoru",
                        f"%{nihai_skor * 100:.1f}",
                        (
                            "KISMİ / HİBRİT MANİPÜLASYON"
                            if hibrit_manipulasyon
                            else ("SAHTE / AI ŞÜPHESİ (≥%50)" if sahte_mi else "Düşük İz (<%50)")
                        ),
                        delta_color="inverse" if sahte_mi else "normal",
                    )
                    st.caption(formul_metin)

                hv2_hiz_html = (
                    f"Özgün Hibrit v2: <b>{ms_hibrit_v2_toplam:.2f} ms</b> &nbsp;|&nbsp;"
                    if hibrit_v2_aktif
                    else ""
                )
                sh_hiz_html = (
                    f"Özgün SahneHibritAg: <b>{ms_sahne_hibrit:.2f} ms</b> &nbsp;|&nbsp;"
                    if sahne_hibrit_aktif
                    else ""
                )
                dis_vit_hiz_html = (
                    f"Dış Referans ViT: <b>{ms_ai_dis:.2f} ms</b> &nbsp;|&nbsp;"
                    if dis_ai_aktif
                    else f"Dış Referans ViT: <b>{BULUT_DIS_MODEL_ETIKET}</b> &nbsp;|&nbsp;"
                )
                st.markdown(
                    f"""<div class="hiz-kutu">
                    ⚡ <b>Donanım ve Hız Göstergesi ({html_lib.escape(donanim_kisa)}):</b>
                    Yüz Tespiti (YuNet/Haar): <b>{ms_yunet:.2f} ms</b> &nbsp;|&nbsp;
                    4 Ana Model: <b>{ms_4model_toplam:.2f} ms</b> &nbsp;|&nbsp;
                    {hv2_hiz_html}
                    {sh_hiz_html}
                    Tam Görsel + FFT/ELA: <b>{ms_tam_gorsel:.2f} ms</b> &nbsp;|&nbsp;
                    MediaPipe: <b>{ms_mediapipe:.2f} ms</b> &nbsp;|&nbsp;
                    {dis_vit_hiz_html}
                    <b>Toplam Birleşik Çıkarım: {ms_cekirdek_toplam:.2f} ms/kare</b>
                    </div>""",
                    unsafe_allow_html=True,
                )

                st.divider()
                st.subheader("A. Tam Görsel/Sahne + MediaPipe Anatomik Oran Kontrolü")
                bcols = st.columns(4, gap="small")
                with bcols[0]:
                    if (not yuz_var) and sahne_hibrit_aktif:
                        sh_k = sahne_hibrit_kareler[sec_tam] if sec_tam < len(sahne_hibrit_kareler) else None
                        sh_p = float(sh_k["prob"]) if sh_k is not None else sahne_hibrit_skoru
                        sh_m = float(sh_k["ms"]) if sh_k is not None else ms_sahne_hibrit
                        sh_g1 = float(sh_k["gate_srm_rgb"]) if sh_k is not None else ort_gate_srm_rgb
                        sh_g2 = float(sh_k["gate_sinyal"]) if sh_k is not None else ort_gate_sinyal
                        st.markdown("**Özgün SahneHibritAg (224×224)**")
                        gorsel(
                            cv2.cvtColor(t_analiz["tam_224"], cv2.COLOR_BGR2RGB),
                            caption=f"SahneHibritAg=%{sh_p*100:.1f} ({sh_m:.1f} ms) | SRM+RGB:%{sh_g1*100:.1f} | FFT+ELA:%{sh_g2*100:.1f}",
                        )
                    else:
                        st.markdown("**Tam Görsel (224×224 Sahne)**")
                        gorsel(
                            cv2.cvtColor(t_analiz["tam_224"], cv2.COLOR_BGR2RGB),
                            caption=f"SahneHibritAg=%{sahne_hibrit_skoru*100:.1f} | Arka Plan Maks=%{ort_arka_plan_max*100:.1f}",
                        )
                with bcols[1]:
                    st.markdown("**Tam Görsel 2B FFT Spektrumu**")
                    gorsel(
                        fft_t_rgb,
                        caption=f"Yüksek Frek: %{t_analiz['yf_oran']:.1f} | 8×8 Blok: {t_analiz['blok_orani']:.3f}",
                    )
                with bcols[2]:
                    st.markdown("**Tam Görsel ELA (Q=90)**")
                    gorsel(
                        ela_t_rgb,
                        caption=f"ELA Ort: {t_analiz['ela_ort']:.2f} | Sahne: %{t_analiz['tam_gorsel_skoru']*100:.1f}",
                    )
                with bcols[3]:
                    st.markdown(f"**MediaPipe Pose & Hands ({ana_ag})**")
                    k_ana_aktif = bool(a_analiz.get("has_anatomy", False))
                    gorsel(
                        a_analiz["cizim_rgb"],
                        caption=(
                            f"Anomali: %{a_analiz['anatomi_skoru']*100:.1f} ({a_analiz['ms_anatomi']:.1f} ms)"
                            if k_ana_aktif
                            else "%0.0 / Tespit Yok (Pasif)"
                        ),
                    )
                    for d_satir in a_analiz["detaylar"]:
                        st.caption(f"• {d_satir}")

                st.divider()
                st.subheader(
                    "B. Çoklu Yöntem ve Açıklanabilirlik Analizi (Grad-CAM, Grad-CAM++, Saliency, Occlusion, 2B FFT, ELA)"
                )
                c_col1, c_col2, c_col3 = st.columns(3, gap="small")
                with c_col1:
                    sec_girdi_turu = st.radio(
                        "XAI uygulanacak bölge:",
                        options=(
                            ["Kırpılmış Yüz (224×224)", "Tam Görsel / Sahne (224×224)"]
                            if yuz_var
                            else ["Tam Görsel / Sahne (224×224)"]
                        ),
                        horizontal=True,
                    )
                with c_col2:
                    xai_model_secenekler = (
                        ["v2_c23", "v2_c40", "c23", "c40", "ai_q95", "ai_q40"]
                        if hibrit_v2_hazir
                        else ["c23", "c40", "ai_q95", "ai_q40"]
                    )
                    sec_model_ad = st.selectbox(
                        "İncelenecek modeli seçin:",
                        options=xai_model_secenekler,
                        index=(xai_model_secenekler.index("ai_q95") if not yuz_var else 0),
                        format_func=lambda x: {
                            "v2_c23": "Özgün Hibrit v2: v2_c23 (SRM+IBN + 2B FFT — Hafif)",
                            "v2_c40": "Özgün Hibrit v2: v2_c40 (SRM+IBN + 2B FFT — Ağır)",
                            "c23": "1. Katman: c23 (Face-Swap — Hafif)",
                            "c40": "1. Katman: c40 (Face-Swap — Ağır)",
                            "ai_q95": "2. Katman: ai_q95 (Sıfırdan AI — Q=95)",
                            "ai_q40": "2. Katman: ai_q40 (Sıfırdan AI — Q=40)",
                        }[x],
                    )
                with c_col3:
                    sec_hedef = st.radio(
                        "Açıklama hedef sınıfı:",
                        options=[1, 0],
                        format_func=lambda x: "Sahte / AI (Sınıf 1)" if x == 1 else "Gerçek (Sınıf 0)",
                        horizontal=True,
                    )

                aktif_kare = (
                    aktif_yuz_bgr
                    if (yuz_var and aktif_yuz_bgr is not None and sec_girdi_turu.startswith("Kırpılmış"))
                    else t_analiz["tam_224"]
                )
                aktif_kare_bytes = np.ascontiguousarray(aktif_kare).tobytes()
                (
                    cam_gc,
                    cam_gcpp,
                    sal_224,
                    occ_224,
                    log_mag,
                    ela_harita,
                    yf_oran,
                    ela_ort,
                    ela_orta_oran,
                    ms_xai,
                ) = coklu_xai_ve_sinyal_onbellekli(aktif_kare_bytes, sec_model_ad, sec_hedef)

                xcols = st.columns(6, gap="small")
                with xcols[0]:
                    gorsel(
                        isi_bindirme_rgb(aktif_kare, cam_gc),
                        caption=f"Grad-CAM\nOrta Kutu: %{orta_kutu_orani(cam_gc):.1f}",
                    )
                with xcols[1]:
                    gorsel(
                        isi_bindirme_rgb(aktif_kare, cam_gcpp),
                        caption=f"Grad-CAM++\nOrta Kutu: %{orta_kutu_orani(cam_gcpp):.1f}",
                    )
                with xcols[2]:
                    gorsel(
                        isi_bindirme_rgb(aktif_kare, sal_224),
                        caption=f"Input Saliency\nOrta Kutu: %{orta_kutu_orani(sal_224):.1f}",
                    )
                with xcols[3]:
                    gorsel(
                        isi_bindirme_rgb(aktif_kare, occ_224),
                        caption=f"Occlusion (32×32)\nOrta Kutu: %{orta_kutu_orani(occ_224):.1f}",
                    )
                with xcols[4]:
                    mag_norm = (log_mag - log_mag.min()) / (log_mag.max() - log_mag.min() + 1e-8)
                    fft_rgb = cv2.cvtColor(
                        cv2.applyColorMap(np.uint8(255 * mag_norm), cv2.COLORMAP_INFERNO),
                        cv2.COLOR_BGR2RGB,
                    )
                    gorsel(fft_rgb, caption=f"2B FFT\nYüksek Frek: %{yf_oran:.1f}")
                with xcols[5]:
                    ela_norm = np.clip(ela_harita / 12.0, 0.0, 1.0)
                    ela_rgb = cv2.cvtColor(
                        cv2.applyColorMap(np.uint8(255 * ela_norm), cv2.COLORMAP_HOT),
                        cv2.COLOR_BGR2RGB,
                    )
                    gorsel(
                        ela_rgb,
                        caption=f"ELA (Q=90)\nOrt: {ela_ort:.2f} | Orta: %{ela_orta_oran:.1f}",
                    )
                st.caption(f"**6'lı XAI + Sinyal Hesaplama Süresi:** `{ms_xai:.1f} ms` (önbellekli)")

                if len(tam_kareler) > 1:
                    st.subheader("C. Kare Bazlı Çok Ölçekli Katman Grafiği")
                    grafik_veri = {
                        "Birleşik Risk (%)": frame_risks_pct,
                        "Tam Görsel (%)": [round(a["tam_gorsel_skoru"] * 100.0, 1) for a in tam_analizler],
                        "Anatomi (%)": [round(a["anatomi_skoru"] * 100.0, 1) for a in anatomi_analizler],
                    }
                    if dis_ai_aktif and all(v is not None for v in dis_vit_kare):
                        grafik_veri["Dış ViT (%)"] = [round(float(v) * 100.0, 1) for v in dis_vit_kare]
                    st.line_chart(grafik_veri)
        except Exception as exc:
            st.error(
                f"⚠️ Analiz sırasında beklenmeyen bir teknik hata oluştu. Lütfen farklı bir görsel veya video ile tekrar deneyin. (Detay: {exc})"
            )
        finally:
            _bellek_temizle()

# --- CANLI SERGİ TEST İSTATİSTİKLERİ (SUPABASE / YEREL SQLITE — KVKK UYUMLU) ---
st.divider()
with st.expander("📊 Canlı Sergi Test İstatistikleri — Anonim Analiz Günlüğü (KVKK Uyumlu)", expanded=False):
    istat = analiz_istatistiklerini_getir(limit=100)
    bas_col1, bas_col2 = st.columns([4, 1], gap="small")
    with bas_col1:
        st.caption(
            f"**Kayıt Modu:** `{istat['kaynak_mod']}` | **KVKK ve Gizlilik Güvencesi:** Veritabanına hiçbir ham fotoğraf, yüz görüntüsü veya dosya adı kaydedilmez; "
            "yalnızca anonim skorlar (`yuz_skoru`, `tam_gorsel_skoru`, `anatomi_skoru`, `nihai_karar`) ve milisaniye işlem süresi (`islem_suresi_ms`) saklanır."
        )
    with bas_col2:
        admin_pin = _admin_pin_al()
        yerel_ortam = _yerel_ortam_mi()
        if admin_pin:
            girilen_pin = st.text_input(
                "Yönetici PIN",
                type="password",
                key="admin_pin_giris",
                placeholder="Sıfırlama için PIN",
                label_visibility="collapsed",
            )
            sifirla_yetkili = bool(girilen_pin == admin_pin)
        else:
            sifirla_yetkili = yerel_ortam

        if st.button(
            "🗑️ Test Geçmişini Sıfırla",
            width="stretch",
            disabled=(istat["toplam"] == 0 or not sifirla_yetkili),
        ):
            analiz_kayitlarini_sifirla()
            st.session_state["kaydedilen_hashler"] = set()
            st.rerun()
        if not admin_pin and not yerel_ortam:
            st.caption("🔒 Bulut ortamında geçmiş sıfırlama için ADMIN_PIN gereklidir.")
        elif admin_pin and not sifirla_yetkili:
            st.caption("🔒 Sıfırlama için geçerli ADMIN_PIN girin.")
    if istat["toplam"] == 0:
        st.info(
            "Henüz kaydedilmiş canlı sergi analizi bulunmuyor. Bir görsel yüklediğinizde veya örnek seçtiğinizde anonim istatistikler burada görüntülenecektir."
        )
    else:
        icols = st.columns(4, gap="small")
        with icols[0]:
            st.metric(
                "Toplam Canlı Test Sayısı",
                f"{istat['toplam']} adet",
                f"Yüzlü: {istat['yuzlu_sayisi']} | Yüzsüz: {istat['yuzsuz_sayisi']}",
            )
        with icols[1]:
            st.metric(
                "Ortalama Çekirdek Çıkarım Süresi",
                f"{istat['ort_sure_ms']:.1f} ms",
                f"Donanım: {cihaz.upper()}",
            )
        with icols[2]:
            st.metric(
                "Sahte / AI Şüphesi Oranı",
                f"%{istat['sahte_orani']:.1f}",
                f"{istat['sahte_sayisi']} Sahte / {istat['gercek_sayisi']} Düşük İz",
            )
        with icols[3]:
            son_k = istat["kayitlar"][0]
            st.metric(
                "Son Analiz Kararı",
                son_k["nihai_karar"],
                f"Nihai Skor: %{float(son_k['nihai_skor'])*100:.1f}",
            )

        g_col1, g_col2 = st.columns(2, gap="medium")
        with g_col1:
            st.markdown("**Karar Dağılımı (Sahte/AI vs. Düşük İz)**")
            karar_df = pd.DataFrame(
                {"Adet": [istat["sahte_sayisi"], istat["gercek_sayisi"]]},
                index=["Sahte / AI Şüphesi (≥%50)", "Düşük İz / Gerçek (<%50)"],
            )
            st.bar_chart(karar_df)
        with g_col2:
            st.markdown("**Son Testlerin Bileşen Skorları (%)**")
            ters_kayitlar = list(reversed(istat["kayitlar"][:20]))
            skor_df = pd.DataFrame(
                {
                    "Yüz Skoru (%)": [round(float(r["yuz_skoru"]) * 100, 1) for r in ters_kayitlar],
                    "Tam Görsel Skoru (%)": [round(float(r["tam_gorsel_skoru"]) * 100, 1) for r in ters_kayitlar],
                    "Nihai Skor (%)": [round(float(r["nihai_skor"]) * 100, 1) for r in ters_kayitlar],
                }
            )
            st.line_chart(skor_df)

        st.markdown("**Son Anonim Analiz Kayıtları (`analiz_kayitlari` tablosu)**")
        tablo_df = pd.DataFrame(istat["kayitlar"][:15])
        st.dataframe(tablo_df, width="stretch", hide_index=True)
