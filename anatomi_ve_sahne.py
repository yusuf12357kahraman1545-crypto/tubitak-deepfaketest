r"""Tam Gorsel (Arka Plan + Govde + Sahne) ve MediaPipe Anatomik Oran / El Tutarliligi Analizi
(Canli Demo Icin Cok Olcekli Genisletme Modulu)."""
import os
import time
import cv2
import numpy as np
from coklu_yontem_analiz import fft_ve_ela_hesapla

try:
    import mediapipe as mp
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    _MEDIAPIPE_IMPORT_HATA = ""
except Exception as _mp_err:
    mp = None
    BaseOptions = None
    PoseLandmarker = None
    PoseLandmarkerOptions = None
    HandLandmarker = None
    HandLandmarkerOptions = None
    VisionRunningMode = None
    _MEDIAPIPE_IMPORT_HATA = f"{type(_mp_err).__name__}: {_mp_err}"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL_YOL = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
HAND_MODEL_YOL = os.path.join(BASE_DIR, "hand_landmarker.task")


MEDIAPIPE_SON_HATA = ""


def mediapipe_modelleri_yukle():
    global MEDIAPIPE_SON_HATA
    MEDIAPIPE_SON_HATA = ""
    if mp is None or BaseOptions is None:
        MEDIAPIPE_SON_HATA = _MEDIAPIPE_IMPORT_HATA or "mediapipe yuklu degil (Bulut Hafif Modu)"
        return None, None
    pose_lm, hand_lm = None, None
    hatalar = []
    cpu_delegate = getattr(getattr(BaseOptions, "Delegate", None), "CPU", None)

    def _base_opts(yol: str):
        try:
            with open(yol, "rb") as f:
                buf = f.read()
            if cpu_delegate is not None:
                try:
                    return BaseOptions(model_asset_buffer=buf, delegate=cpu_delegate)
                except Exception:
                    pass
            return BaseOptions(model_asset_buffer=buf)
        except Exception:
            return BaseOptions(model_asset_path=yol)

    if os.path.exists(POSE_MODEL_YOL):
        try:
            pose_opts = PoseLandmarkerOptions(
                base_options=_base_opts(POSE_MODEL_YOL),
                running_mode=VisionRunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.50,
                min_pose_presence_confidence=0.50,
            )
            pose_lm = PoseLandmarker.create_from_options(pose_opts)
        except Exception as e1:
            try:
                pose_opts = PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=POSE_MODEL_YOL),
                    running_mode=VisionRunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.50,
                    min_pose_presence_confidence=0.50,
                )
                pose_lm = PoseLandmarker.create_from_options(pose_opts)
            except Exception as e2:
                hatalar.append(f"pose:{str(e2)[:70]}")
                pose_lm = None
    if os.path.exists(HAND_MODEL_YOL):
        try:
            hand_opts = HandLandmarkerOptions(
                base_options=_base_opts(HAND_MODEL_YOL),
                running_mode=VisionRunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.60,
                min_hand_presence_confidence=0.60,
            )
            hand_lm = HandLandmarker.create_from_options(hand_opts)
        except Exception as e3:
            try:
                hand_opts = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=HAND_MODEL_YOL),
                    running_mode=VisionRunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.60,
                    min_hand_presence_confidence=0.60,
                )
                hand_lm = HandLandmarker.create_from_options(hand_opts)
            except Exception as e4:
                hatalar.append(f"hand:{str(e4)[:70]}")
                hand_lm = None
    if hatalar:
        MEDIAPIPE_SON_HATA = " | ".join(hatalar)[:140]
    return pose_lm, hand_lm


def _mesafe(p1, p2):
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def _aralik_anomali(deger, alt, ust, tolerans):
    """Deger [alt, ust] araligindaysa 0.0, disindaysa sapma miktarina gore [0, 1] arasi anomali dondurur."""
    if deger < alt:
        return float(np.clip((alt - deger) / (tolerans + 1e-8), 0.0, 1.0))
    if deger > ust:
        return float(np.clip((deger - ust) / (tolerans + 1e-8), 0.0, 1.0))
    return 0.0


def tam_gorsel_analiz_et(img_bgr, model_ai_q95=None, model_ai_q40=None, olasilik_ve_sure_fn=None):
    """Tam gorsel uzerinde yalnizca orijinal cozunurluklu adli sinyal (2B FFT + Q=90 ELA + 8x8 blok)
    hesaplar. Eski tam-kare yuz modeli (ai_q95/ai_q40) gecisi kaldirilmistir (SahneHibritAg aktiftir)."""
    t_bas = time.perf_counter()
    tam_224 = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)

    t_sinyal = time.perf_counter()
    # ELA ve 8x8 JPEG blok izi orijinal cozunurluklu img_bgr uzerinde (resize oncesi) hesaplanir
    log_mag, radyal_profil, ela_harita, yf_oran, of_oran, ela_ort, ela_orta_oran, blok_orani = fft_ve_ela_hesapla(img_bgr)
    ms_fft_ela = (time.perf_counter() - t_sinyal) * 1000.0

    # 2B FFT yuksek frekans ve ELA sinyali katkisi
    fft_skor = float(np.clip((yf_oran - 58.0) / 22.0, 0.0, 1.0))
    ela_skor = float(np.clip((ela_ort - 0.80) / 2.50, 0.0, 1.0))
    sinyal_skor = 0.70 * fft_skor + 0.30 * ela_skor

    tam_gorsel_skoru = float(np.clip(sinyal_skor, 0.0, 1.0))
    ms_toplam = (time.perf_counter() - t_bas) * 1000.0
    return {
        "tam_224": tam_224,
        "p_q95": 0.0,
        "p_q40": 0.0,
        "ms_model": 0.0,
        "ms_fft_ela": float(ms_fft_ela),
        "ms_toplam": float(ms_toplam),
        "yf_oran": float(yf_oran),
        "ela_ort": float(ela_ort),
        "blok_orani": float(blok_orani),
        "model_skor": 0.0,
        "sinyal_skor": float(sinyal_skor),
        "tam_gorsel_skoru": tam_gorsel_skoru,
        "log_mag": log_mag,
        "ela_harita": ela_harita,
    }


def arka_plan_yamalari_cikar(img_bgr, face_boxes=None, top_k: int = 3, yama_boyut: int = 224):
    """Tespit edilen yuz kutularini (%15 marjla) maskeleyerek yuz disindaki arka plan bolgelerinden
    Sobel/Laplacian kenar ve yazi yogunlugu en yuksek top_k adet orijinal cozunurluklu yama cikarir.
    Donus: [(yama_224_bgr, (x1, y1, x2, y2), enerji_skoru), ...]"""
    if img_bgr is None or img_bgr.size == 0:
        return []
    h, w = img_bgr.shape[:2]
    min_k = min(h, w)
    if min_k < 260:
        return []

    # Yuz maskesi (True = yuz bolgesi, arka plan yamasi burayla yuksek oranda cakismamali)
    yuz_maske = np.zeros((h, w), dtype=np.uint8)
    for box in (face_boxes or []):
        try:
            bx1, by1, bx2, by2 = [int(round(float(v))) for v in box[:4]]
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            mx, my = int(round(bw * 0.15)), int(round(bh * 0.15))
            x1 = max(0, bx1 - mx)
            y1 = max(0, by1 - my)
            x2 = min(w, bx2 + mx)
            y2 = min(h, by2 + my)
            if x2 > x1 and y2 > y1:
                yuz_maske[y1:y2, x1:x2] = 1
        except Exception:
            continue

    gri = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gri, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gri, cv2.CV_32F, 0, 1, ksize=3)
    kenar = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(gri, cv2.CV_32F))
    detay_harita = 0.65 * kenar + 0.35 * lap

    # Orijinal cozunurlukte dengeli yama boyutu (poster/raf/nesneyi tam alacak kadar genis, detayi koruyacak kadar yakin)
    pw = int(np.clip(round(min_k * 0.38), 224, min(420, min_k)))
    ph = pw
    adim = max(64, pw // 2)

    ys = list(range(0, max(1, h - ph + 1), adim))
    if ys and ys[-1] != h - ph:
        ys.append(h - ph)
    xs = list(range(0, max(1, w - pw + 1), adim))
    if xs and xs[-1] != w - pw:
        xs.append(w - pw)

    adaylar = []
    for y1 in ys:
        for x1 in xs:
            x2, y2 = x1 + pw, y1 + ph
            if x2 > w or y2 > h:
                continue
            yuz_oran = float(yuz_maske[y1:y2, x1:x2].mean())
            if yuz_oran > 0.20:
                continue
            # Duz tek-renk duvar/karanlik perde yerine detay/yazi/nesne tasiyan bolgeleri one cikar
            yama_gri = gri[y1:y2, x1:x2]
            if float(yama_gri.std()) < 14.0:
                continue
            enerji = float(detay_harita[y1:y2, x1:x2].mean())
            adaylar.append((enerji, (x1, y1, x2, y2)))

    adaylar.sort(key=lambda t: t[0], reverse=True)

    secilen = []
    for enerji, (x1, y1, x2, y2) in adaylar:
        cakisma = False
        for _, (sx1, sy1, sx2, sy2), _ in secilen:
            ix1, iy1 = max(x1, sx1), max(y1, sy1)
            ix2, iy2 = min(x2, sx2), min(y2, sy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / float(pw * ph) > 0.25:
                    cakisma = True
                    break
        if cakisma:
            continue
        ham_yama = img_bgr[y1:y2, x1:x2]
        interp = cv2.INTER_AREA if pw > yama_boyut else cv2.INTER_LINEAR
        yama_224 = cv2.resize(ham_yama, (yama_boyut, yama_boyut), interpolation=interp)
        secilen.append((yama_224, (x1, y1, x2, y2), round(enerji, 2)))
        if len(secilen) >= top_k:
            break

    return secilen


def _bgr_to_rgb_uint8(img_girdi) -> np.ndarray:
    """OpenCV BGR/BGRA/gri veya PIL.Image girdisini guvenli bicimde bitisik RGB uint8 NumPy dizisine cevirir."""
    if not isinstance(img_girdi, np.ndarray):
        arr = np.asarray(img_girdi)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return np.ascontiguousarray(arr, dtype=np.uint8)
    arr = img_girdi
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        rgb_arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        rgb_arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    else:
        rgb_arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb_arr, dtype=np.uint8)


def _pasif_anatomi_sonuc(cizim_rgb: np.ndarray, t0: float, not_metni: str) -> dict:
    return {
        "anatomi_skoru": 0.0,
        "has_anatomy": False,
        "pose_bulundu": False,
        "pose_modu": "yok",
        "el_sayisi": 0,
        "ms_anatomi": float((time.perf_counter() - t0) * 1000.0),
        "durum": "%0.0 / Tespit Yok (Pasif)",
        "detaylar": [not_metni],
        "cizim_rgb": cizim_rgb,
    }


def _eklem_karede_mi(lm_pt, marj: float = 0.02) -> bool:
    """Landmark'in normalize (x, y) koordinatlarinin goruntu sinirlari icinde oldugunu dogrular."""
    return (marj <= float(lm_pt.x) <= 1.0 - marj) and (marj <= float(lm_pt.y) <= 1.0 - marj)


def _ust_govde_oran_ve_doku_analiz(rgb_arr: np.ndarray, nose, l_ear, r_ear, l_sh, r_sh, cizim_rgb: np.ndarray):
    """Portre/ust govde karelerinde omuz-bas orani, boyun/omuz dikey orani ve
    ust govde-yuz cilt/doku/parlaklik tutarliligini olcer."""
    h, w = rgb_arr.shape[:2]
    alt_skorlar = []
    detaylar = []

    bas_gen = _mesafe(l_ear, r_ear)
    omuz_gen = _mesafe(l_sh, r_sh)
    orta_omuz_y = 0.5 * (l_sh[1] + r_sh[1])
    if bas_gen < 16.0 or omuz_gen < 24.0:
        return alt_skorlar, detaylar

    # 1) Omuz / Bas Genisligi Orani (dogal insan araligi: ~1.60 - 3.05)
    omuz_bas_oran = omuz_gen / bas_gen
    s_ob = _aralik_anomali(omuz_bas_oran, 1.60, 3.05, 0.65)
    alt_skorlar.append(s_ob)
    detaylar.append(f"Omuz/Baş genişlik oranı: {omuz_bas_oran:.2f} (anomali: %{s_ob*100:.0f})")

    # 2) Bas-Omuz Dikey Orani (burun -> omuz hatti / kulak-kulak bas genisligi; dogal: 0.72 - 1.22)
    boyun_uz = abs(orta_omuz_y - nose[1])
    boyun_bas_oran = boyun_uz / bas_gen
    s_bb = _aralik_anomali(boyun_bas_oran, 0.72, 1.22, 0.35)
    alt_skorlar.append(s_bb)
    detaylar.append(f"Baş–Omuz dikey oranı: {boyun_bas_oran:.2f} (anomali: %{s_bb*100:.0f})")

    # 3) Ust Govde / Gogus Bolgesi Oran ve Doku Tutarliligi (YCrCb ∩ HSV ∩ dusuk desen varyansi)
    fx1 = int(max(0, nose[0] - 0.65 * bas_gen))
    fy1 = int(max(0, nose[1] - 0.75 * bas_gen))
    fx2 = int(min(w, nose[0] + 0.65 * bas_gen))
    fy2 = int(min(h, nose[1] + 0.75 * bas_gen))

    cx1 = int(max(0, min(l_sh[0], r_sh[0])))
    cx2 = int(min(w, max(l_sh[0], r_sh[0])))
    cy1 = int(max(0, orta_omuz_y))
    cy2 = int(min(h, orta_omuz_y + 1.80 * bas_gen))

    if (fx2 - fx1) >= 24 and (fy2 - fy1) >= 24 and (cx2 - cx1) >= 32 and (cy2 - cy1) >= 32:
        bgr_tmp = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        ycrcb = cv2.cvtColor(bgr_tmp, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(bgr_tmp, cv2.COLOR_BGR2HSV)
        m_y = cv2.inRange(ycrcb, np.array([60, 135, 85], dtype=np.uint8), np.array([255, 175, 130], dtype=np.uint8))
        m_h = cv2.inRange(hsv, np.array([0, 25, 70], dtype=np.uint8), np.array([22, 180, 255], dtype=np.uint8))
        skin = cv2.bitwise_and(m_y, m_h)

        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        sq_blur = cv2.GaussianBlur(gray * gray, (9, 9), 0)
        local_std = np.sqrt(np.maximum(0.0, sq_blur - blur * blur))
        smooth_skin = ((skin > 0) & (local_std < 18.0)).astype(np.uint8) * 255

        face_mask = smooth_skin[fy1:fy2, fx1:fx2]
        chest_mask = smooth_skin[cy1:cy2, cx1:cx2]
        face_px = int((face_mask > 0).sum())
        chest_px = int((chest_mask > 0).sum())

        if face_px >= 200 and chest_px >= 200:
            face_box_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            chest_face_ratio = chest_px / float(face_px)

            num_l, _, stats, _ = cv2.connectedComponentsWithStats(chest_mask)
            largest_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_l > 1 else 0
            cc_face_ratio = largest_cc / float(face_box_area)

            # Ust govde / gogus bolgesi orantisiz hacim kontrolu
            s_hacim1 = _aralik_anomali(chest_face_ratio, 0.0, 1.10, 0.55)
            s_hacim2 = _aralik_anomali(cc_face_ratio, 0.0, 0.50, 0.45)
            s_hacim = float(np.clip(max(s_hacim1, s_hacim2), 0.0, 1.0))
            if s_hacim > 0.0 or chest_face_ratio >= 0.65:
                alt_skorlar.append(s_hacim)
                detaylar.append(
                    f"Üst gövde/yüz alan oranı: {chest_face_ratio:.2f}× (baskın bölge: {cc_face_ratio:.2f}×, anomali: %{s_hacim*100:.0f})"
                )
                cv2.rectangle(cizim_rgb, (cx1, cy1), (cx2, cy2), (56, 189, 248), 2)

            # Yuz vs ust govde mikro-doku (Laplacian) ve sentetik parlaklik (specular) tutarliligi
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
            face_lap = float(lap[fy1:fy2, fx1:fx2][face_mask > 0].mean())
            chest_lap = float(lap[cy1:cy2, cx1:cx2][chest_mask > 0].mean())
            if face_lap > 1.0:
                lap_ratio = chest_lap / face_lap
                s_doku = _aralik_anomali(lap_ratio, 0.65, 1.30, 0.45)
                v_ch = hsv[cy1:cy2, cx1:cx2, 2]
                spec_ratio = float(((v_ch > 215) & (chest_mask > 0)).sum() / max(chest_px, 1))
                s_parlak = _aralik_anomali(spec_ratio, 0.0, 0.16, 0.18)
                s_yuzey = float(np.clip(max(s_doku, s_parlak), 0.0, 1.0))
                if s_yuzey > 0.0:
                    alt_skorlar.append(s_yuzey)
                    detaylar.append(
                        f"Üst gövde doku/parlaklık tutarsızlığı: doku×{lap_ratio:.2f}, parlaklık %{spec_ratio*100:.1f} (anomali: %{s_yuzey*100:.0f})"
                    )

    return alt_skorlar, detaylar


def _yunet_ust_govde_yedek_analiz(rgb_arr: np.ndarray, face_box, cizim_rgb: np.ndarray):
    """MediaPipe bulutta cevrimdisi oldugunda (veya yalnizca portre/ust govde gorundugunde)
    YuNet yuz kutusunu referans alarak boyun-altindaki ust govde / gogus bolgesinde
    abartili oran, baskin cilt hacmi ve yuz-govde doku/parlaklik tutarsizligini olcer."""
    h, w = rgb_arr.shape[:2]
    try:
        fx1, fy1, fx2, fy2 = [int(round(float(v))) for v in face_box[:4]]
    except Exception:
        return [], [], ""
    fw, fh = max(1, fx2 - fx1), max(1, fy2 - fy1)
    # Yakin yuz kirpimlarinda (ornegin 224x224) govde gorunmedigi icin pasif kal
    if min(h, w) < 260 or (h - fy2) < int(round(0.60 * fh)) or fw < 36 or fh < 40:
        return [], [], ""

    cx1 = int(max(0, round(fx1 - 1.05 * fw)))
    cx2 = int(min(w, round(fx2 + 1.05 * fw)))
    cy1 = int(min(h, round(fy2 + 0.12 * fh)))
    cy2 = int(min(h, round(fy2 + 1.85 * fh)))
    if (cx2 - cx1) < 40 or (cy2 - cy1) < 40:
        return [], [], ""

    bgr_tmp = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    ycrcb = cv2.cvtColor(bgr_tmp, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr_tmp, cv2.COLOR_BGR2HSV)
    m_y = cv2.inRange(ycrcb, np.array([60, 135, 85], dtype=np.uint8), np.array([255, 175, 130], dtype=np.uint8))
    m_h = cv2.inRange(hsv, np.array([0, 25, 70], dtype=np.uint8), np.array([22, 180, 255], dtype=np.uint8))
    skin = cv2.bitwise_and(m_y, m_h)

    face_roi_ycrcb = ycrcb[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2)]
    face_skin_init = skin[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2)]
    if int((face_skin_init > 0).sum()) >= 150:
        f_cr = float(np.median(face_roi_ycrcb[:, :, 1][face_skin_init > 0]))
        f_cb = float(np.median(face_roi_ycrcb[:, :, 2][face_skin_init > 0]))
        # Kisinin gercek yuz ten rengine yakin pikselleri sec (bej duvar/tisort yanlis pozitifini engeller)
        ton_esles = (
            (np.abs(ycrcb[:, :, 1].astype(np.float32) - f_cr) <= 10.0)
            & (np.abs(ycrcb[:, :, 2].astype(np.float32) - f_cb) <= 10.0)
        )
        skin = ((skin > 0) & ton_esles).astype(np.uint8) * 255

    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    sq_blur = cv2.GaussianBlur(gray * gray, (9, 9), 0)
    local_std = np.sqrt(np.maximum(0.0, sq_blur - blur * blur))
    smooth_skin = ((skin > 0) & (local_std < 18.0)).astype(np.uint8) * 255

    face_mask = smooth_skin[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2)]
    chest_mask = smooth_skin[cy1:cy2, cx1:cx2]
    face_px = int((face_mask > 0).sum())
    chest_px = int((chest_mask > 0).sum())
    if face_px < 200 or chest_px < 300:
        return [], [], ""

    alt_skorlar = []
    detaylar = []
    manipule_bolge = ""

    face_box_area = max(1, fw * fh)
    chest_face_ratio = chest_px / float(face_px)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(chest_mask)
    largest_cc = int(stats[1:, cv2.CC_STAT_AREA].max()) if num_l > 1 else 0
    cc_face_ratio = largest_cc / float(face_box_area)

    s_hacim1 = _aralik_anomali(chest_face_ratio, 0.0, 1.35, 0.65)
    s_hacim2 = _aralik_anomali(cc_face_ratio, 0.0, 0.68, 0.45)
    s_hacim = float(np.clip(max(s_hacim1, s_hacim2), 0.0, 1.0))
    if s_hacim < 0.35:
        return [], [], ""
    alt_skorlar.append(s_hacim)
    detaylar.append(
        f"Göğüs / üst gövde hacim oranı: {chest_face_ratio:.2f}× (baskın bölge: {cc_face_ratio:.2f}×, anomali: %{s_hacim*100:.0f})"
    )
    cv2.rectangle(cizim_rgb, (cx1, cy1), (cx2, cy2), (245, 158, 11) if s_hacim >= 0.5 else (56, 189, 248), 2)

    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    face_lap = float(lap[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2)][face_mask > 0].mean())
    chest_lap = float(lap[cy1:cy2, cx1:cx2][chest_mask > 0].mean())
    if face_lap > 1.0:
        lap_ratio = chest_lap / face_lap
        s_doku = _aralik_anomali(lap_ratio, 0.65, 1.30, 0.45)
        v_ch = hsv[cy1:cy2, cx1:cx2, 2]
        spec_ratio = float(((v_ch > 215) & (chest_mask > 0)).sum() / max(chest_px, 1))
        s_parlak = _aralik_anomali(spec_ratio, 0.0, 0.16, 0.18)
        s_yuzey = float(np.clip(max(s_doku, s_parlak), 0.0, 1.0))
        if s_yuzey > 0.0:
            alt_skorlar.append(s_yuzey)
            detaylar.append(
                f"Göğüs / üst gövde doku-parlaklık tutarsızlığı: doku×{lap_ratio:.2f}, parlaklık %{spec_ratio*100:.1f} (anomali: %{s_yuzey*100:.0f})"
            )

    if s_hacim >= 0.45:
        manipule_bolge = "Üst Gövde / Göğüs"
        detaylar.append(
            "Bölgesel tespit: Üst gövde / göğüs bölgesinde abartılı hacim veya yapay doku/parlaklık manipülasyonu şüphesi."
        )
    return alt_skorlar, detaylar, manipule_bolge


def anatomi_analiz_et(img_bgr, pose_lm, hand_lm, face_boxes=None):
    """MediaPipe Pose ve Hands (ve bulutta cevrimdisiysa YuNet ust-govde yedek analizi) ile
    tam govde, ust govde/gogus orani-doku tutarliligi ve el/parmak oranlarini inceleyerek
    [0, 1] arasinda Anatomik Anomali Skoru, manipule bolge etiketi ve ms suresi uretir."""
    t0 = time.perf_counter()
    rgb_arr = _bgr_to_rgb_uint8(img_bgr)
    h, w = rgb_arr.shape[:2]
    cizim_rgb = rgb_arr.copy()

    alt_skorlar = []
    detaylar = []
    pose_bulundu = False
    pose_modu = "yok"
    el_sayisi = 0
    manipule_bolge = ""

    mp_img = None
    if mp is not None and (pose_lm is not None or hand_lm is not None):
        try:
            mp_img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_arr, dtype=np.uint8),
            )
        except Exception:
            mp_img = None

    # 1) POSE (Tam Govde VEYA Ust Govde/Portre — kare-ici + gorunurluk dogrulamali)
    if pose_lm is not None and mp_img is not None:
        try:
            pose_res = pose_lm.detect(mp_img)
        except Exception:
            pose_res = None
        if pose_res is not None and pose_res.pose_landmarks and len(pose_res.pose_landmarks) > 0:
            lm = pose_res.pose_landmarks[0]

            def pt(idx):
                return (
                    lm[idx].x * w,
                    lm[idx].y * h,
                    float(getattr(lm[idx], "visibility", 0.0) or 0.0),
                    float(getattr(lm[idx], "z", 0.0) or 0.0),
                    _eklem_karede_mi(lm[idx]),
                )

            temel_eklemler = (11, 12, 13, 14, 23, 24)  # omuz, dirsek, kalca
            ana_govde_eklemler = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
            ort_temel_vis = float(np.mean([pt(idx)[2] for idx in temel_eklemler]))
            gorunur_eklem_sayisi = sum(
                1 for idx in ana_govde_eklemler if pt(idx)[2] >= 0.65 and pt(idx)[4]
            )
            tam_govde_gecerli = (
                ort_temel_vis >= 0.65
                and gorunur_eklem_sayisi >= 6
                and pt(11)[4] and pt(12)[4] and pt(23)[4] and pt(24)[4]
            )

            nose, l_ear, r_ear = pt(0), pt(7), pt(8)
            l_sh, r_sh = pt(11), pt(12)
            l_el, r_el = pt(13), pt(14)
            l_wr, r_wr = pt(15), pt(16)
            l_hp, r_hp = pt(23), pt(24)

            orta_omuz_y = 0.5 * (l_sh[1] + r_sh[1])
            ust_govde_gecerli = (
                (not tam_govde_gecerli)
                and all(p[2] >= 0.65 and p[4] for p in (nose, l_ear, r_ear, l_sh, r_sh))
                and ((h - orta_omuz_y) >= 0.20 * h)
                and (_mesafe(l_sh, r_sh) > 24.0)
                and (_mesafe(l_ear, r_ear) > 16.0)
            )

            if tam_govde_gecerli or ust_govde_gecerli:
                pose_bulundu = True
                pose_modu = "tam_govde" if tam_govde_gecerli else "ust_govde"

                baglantilar = [
                    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)
                ]
                for i1, i2 in baglantilar:
                    p1, p2 = pt(i1), pt(i2)
                    if p1[2] >= 0.65 and p2[2] >= 0.65 and p1[4] and p2[4]:
                        cv2.line(cizim_rgb, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 230, 118), 2)
                for idx in (0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                    p = pt(idx)
                    if p[2] >= 0.65 and p[4]:
                        cv2.circle(cizim_rgb, (int(p[0]), int(p[1])), 4, (255, 82, 82), -1)

                # Ust govde / bas-omuz-govde oran ve doku kontrolu (hem tam hem ust govdede)
                if all(p[2] >= 0.65 and p[4] for p in (nose, l_ear, r_ear, l_sh, r_sh)):
                    ug_skorlar, ug_detaylar = _ust_govde_oran_ve_doku_analiz(
                        rgb_arr, nose, l_ear, r_ear, l_sh, r_sh, cizim_rgb
                    )
                    alt_skorlar.extend(ug_skorlar)
                    detaylar.extend(ug_detaylar)

                if tam_govde_gecerli:
                    omuz_gen = _mesafe(l_sh, r_sh) if (l_sh[2] >= 0.65 and r_sh[2] >= 0.65) else 0.0
                    orta_omuz = ((l_sh[0] + r_sh[0]) * 0.5, (l_sh[1] + r_sh[1]) * 0.5)
                    orta_kalca = ((l_hp[0] + r_hp[0]) * 0.5, (l_hp[1] + r_hp[1]) * 0.5)
                    govde_boy = _mesafe(orta_omuz, orta_kalca) if (l_hp[2] >= 0.65 and r_hp[2] >= 0.65) else 0.0

                    # Perspektif / omuz donuklugu filtresi: kamera acisi nedeniyle 2B kisa gorunmeyi AI anomalisi sayma
                    omuz_z_fark = abs(l_sh[3] - r_sh[3])
                    yan_donuk_pose = (omuz_z_fark > 0.14) or (
                        govde_boy > 12.0 and omuz_gen > 0.0 and (omuz_gen / govde_boy) < 0.42
                    )

                    if yan_donuk_pose:
                        detaylar.append(
                            f"Omuz perspektif dönüklüğü tespit edildi (Δz={omuz_z_fark:.2f}) — 2B gövde/kol projeksiyon oranları filtrelendi."
                        )
                    else:
                        # a) Omuz / Kalca ve Govde / Omuz Orani
                        if omuz_gen > 12.0 and l_hp[2] >= 0.65 and r_hp[2] >= 0.65:
                            kalca_gen = _mesafe(l_hp, r_hp)
                            if kalca_gen > 8.0:
                                omuz_kalca_oran = omuz_gen / kalca_gen
                                s_ok = _aralik_anomali(omuz_kalca_oran, 0.85, 2.15, 0.65)
                                alt_skorlar.append(s_ok)
                                detaylar.append(f"Omuz/Kalça oranı: {omuz_kalca_oran:.2f} (anomali: %{s_ok*100:.0f})")

                            if govde_boy > 12.0:
                                govde_omuz_oran = govde_boy / omuz_gen
                                s_go = _aralik_anomali(govde_omuz_oran, 0.95, 2.35, 0.70)
                                alt_skorlar.append(s_go)
                                detaylar.append(f"Gövde/Omuz oranı: {govde_omuz_oran:.2f} (anomali: %{s_go*100:.0f})")

                        # b) Sol - Sag Ust Kol Simetrisi (derinlik / ileri uzatma perspektif korumali)
                        if all(p[2] >= 0.65 and p[4] for p in (l_sh, l_el, r_sh, r_el)):
                            kol_z_fark = abs(abs(l_el[3] - l_sh[3]) - abs(r_el[3] - r_sh[3]))
                            sol_ust_kol = _mesafe(l_sh, l_el)
                            sag_ust_kol = _mesafe(r_sh, r_el)
                            if max(sol_ust_kol, sag_ust_kol) > 10.0 and kol_z_fark <= 0.16:
                                fark_ust = abs(sol_ust_kol - sag_ust_kol) / max(sol_ust_kol, sag_ust_kol)
                                s_uk = _aralik_anomali(fark_ust, 0.0, 0.32, 0.35)
                                alt_skorlar.append(s_uk)
                                detaylar.append(f"Sol–Sağ üst kol farkı: %{fark_ust*100:.1f} (anomali: %{s_uk*100:.0f})")

                        # c) Sol - Sag On Kol (Forearm) Simetrisi (derinlik perspektif korumali)
                        if all(p[2] >= 0.65 and p[4] for p in (l_el, l_wr, r_el, r_wr)):
                            onkol_z_fark = abs(abs(l_wr[3] - l_el[3]) - abs(r_wr[3] - r_el[3]))
                            sol_on_kol = _mesafe(l_el, l_wr)
                            sag_on_kol = _mesafe(r_el, r_wr)
                            if max(sol_on_kol, sag_on_kol) > 10.0 and onkol_z_fark <= 0.16:
                                fark_on = abs(sol_on_kol - sag_on_kol) / max(sol_on_kol, sag_on_kol)
                                s_ok2 = _aralik_anomali(fark_on, 0.0, 0.35, 0.35)
                                alt_skorlar.append(s_ok2)
                                detaylar.append(f"Sol–Sağ ön kol farkı: %{fark_on*100:.1f} (anomali: %{s_ok2*100:.0f})")
                else:
                    # Ust govde modunda her iki dirsek gorunurse ust kol simetrisini de ekle
                    if all(p[2] >= 0.65 and p[4] for p in (l_sh, l_el, r_sh, r_el)):
                        kol_z_fark = abs(abs(l_el[3] - l_sh[3]) - abs(r_el[3] - r_sh[3]))
                        sol_ust_kol = _mesafe(l_sh, l_el)
                        sag_ust_kol = _mesafe(r_sh, r_el)
                        if max(sol_ust_kol, sag_ust_kol) > 10.0 and kol_z_fark <= 0.25:
                            fark_ust = abs(sol_ust_kol - sag_ust_kol) / max(sol_ust_kol, sag_ust_kol)
                            s_uk = _aralik_anomali(fark_ust, 0.0, 0.32, 0.35)
                            alt_skorlar.append(s_uk)
                            detaylar.append(f"Sol–Sağ üst kol farkı: %{fark_ust*100:.1f} (anomali: %{s_uk*100:.0f})")

    # 2) HANDS (El ve Parmak Oran Tutarliligi — el guveni >= 0.65 + yumruk/bukulu parmak filtresi)
    if hand_lm is not None and mp_img is not None:
        try:
            hand_res = hand_lm.detect(mp_img)
        except Exception:
            hand_res = None
        if hand_res is not None and hand_res.hand_landmarks:
            handedness_list = getattr(hand_res, "handedness", None) or []
            for h_idx, hlm in enumerate(hand_res.hand_landmarks):
                h_score = 1.0
                if h_idx < len(handedness_list) and handedness_list[h_idx]:
                    h_score = float(getattr(handedness_list[h_idx][0], "score", 0.0) or 0.0)
                if h_score < 0.65:
                    continue
                pts = [(p.x * w, p.y * h) for p in hlm]
                avuc_boy = _mesafe(pts[0], pts[9])  # wrist -> middle_mcp
                if avuc_boy <= 10.0:
                    continue
                el_sayisi += 1
                for p in pts:
                    cv2.circle(cizim_rgb, (int(p[0]), int(p[1])), 3, (255, 214, 0), -1)

                parmak_zincirleri = [
                    (5, 6, 7, 8),     # isaret
                    (9, 10, 11, 12),  # orta
                    (13, 14, 15, 16), # yuzuk
                    (17, 18, 19, 20), # serce
                ]
                parmak_oranlari = []
                bukulu_parmak_sayisi = 0
                for m, p1, p2, tip in parmak_zincirleri:
                    uzunluk = _mesafe(pts[m], pts[p1]) + _mesafe(pts[p1], pts[p2]) + _mesafe(pts[p2], pts[tip])
                    duz_mesafe = _mesafe(pts[m], pts[tip])
                    duzluk = duz_mesafe / max(uzunluk, 1e-6)
                    bilek_uc = _mesafe(pts[0], pts[tip])
                    bilek_pip = _mesafe(pts[0], pts[p1])
                    if duzluk < 0.72 or bilek_uc <= bilek_pip * 1.05:
                        bukulu_parmak_sayisi += 1
                    parmak_oranlari.append(uzunluk / avuc_boy)

                if bukulu_parmak_sayisi >= 2:
                    detaylar.append(
                        f"El #{el_sayisi} (güven %{h_score*100:.0f}): yumruk/bükülü parmak pozu ({bukulu_parmak_sayisi}/4 bükülü) — yanlış pozitif filtresi uygulandı."
                    )
                    continue

                ort_parmak_avuc = float(np.mean(parmak_oranlari))
                s_el1 = _aralik_anomali(ort_parmak_avuc, 0.45, 1.45, 0.50)
                s_el2 = 0.45 if parmak_oranlari[1] < parmak_oranlari[3] * 0.85 else 0.0
                s_el = float(np.clip(max(s_el1, s_el2), 0.0, 1.0))
                alt_skorlar.append(s_el)
                detaylar.append(
                    f"El #{el_sayisi} (güven %{h_score*100:.0f}) parmak/avuç oranı: {ort_parmak_avuc:.2f} (anomali: %{s_el*100:.0f})"
                )

    # 3) YUNET UST-GOVDE / GOGUS YEDEK ANALIZI (MediaPipe bulutta pasifse veya pose bulamadiysa)
    if (not pose_bulundu) and face_boxes:
        y_skorlar, y_detaylar, y_bolge = _yunet_ust_govde_yedek_analiz(rgb_arr, face_boxes[0], cizim_rgb)
        if y_skorlar:
            pose_bulundu = True
            pose_modu = "ust_govde_yunet"
            alt_skorlar.extend(y_skorlar)
            detaylar.extend(y_detaylar)
            if y_bolge:
                manipule_bolge = y_bolge

    ms_anatomi = (time.perf_counter() - t0) * 1000.0
    has_anatomy = bool(pose_bulundu or el_sayisi > 0)
    pose_etiket = (
        "Tam Gövde"
        if pose_modu == "tam_govde"
        else (
            "Üst Gövde (Portre/Göğüs)"
            if pose_modu in ("ust_govde", "ust_govde_yunet")
            else "Yok"
        )
    )
    if has_anatomy and alt_skorlar:
        anatomi_skoru = float(np.clip(0.65 * max(alt_skorlar) + 0.35 * float(np.mean(alt_skorlar)), 0.0, 1.0))
        if not manipule_bolge and anatomi_skoru >= 0.50:
            if el_sayisi > 0 and any("parmak/avuç" in d.lower() for d in detaylar):
                manipule_bolge = "El / Parmak"
            elif pose_modu == "tam_govde":
                manipule_bolge = "Tam Vücut / Oran"
            else:
                manipule_bolge = "Üst Gövde / Göğüs"
        durum = f"Pose: {pose_etiket} | El: {el_sayisi} adet ({len(alt_skorlar)} oran ölçüldü)" + (
            f" | Bölge: {manipule_bolge}" if manipule_bolge else ""
        )
    elif has_anatomy:
        anatomi_skoru = 0.0
        durum = f"Pose: {pose_etiket} | El: {el_sayisi} adet (%0.0 anomali)"
    else:
        has_anatomy = False
        anatomi_skoru = 0.0
        durum = "%0.0 / Tespit Yok (Pasif)"
        detaylar.append("Geçerli insan gövdesi veya eli tespit edilmedi — anatomi katmanı pasif (%0 ağırlık).")

    return {
        "anatomi_skoru": anatomi_skoru,
        "has_anatomy": has_anatomy,
        "pose_bulundu": pose_bulundu,
        "pose_modu": pose_modu,
        "el_sayisi": el_sayisi,
        "manipule_bolge": manipule_bolge,
        "ms_anatomi": float(ms_anatomi),
        "durum": durum,
        "detaylar": detaylar,
        "cizim_rgb": cizim_rgb,
    }
