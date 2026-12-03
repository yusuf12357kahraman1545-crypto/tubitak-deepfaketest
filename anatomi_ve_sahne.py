r"""Tam Gorsel (Arka Plan + Govde + Sahne) ve MediaPipe Anatomik Oran / El Tutarliligi Analizi
(Canli Demo Icin Cok Olcekli Genisletme Modulu)."""
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from coklu_yontem_analiz import fft_ve_ela_hesapla

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL_YOL = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
HAND_MODEL_YOL = os.path.join(BASE_DIR, "hand_landmarker.task")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def mediapipe_modelleri_yukle():
    pose_lm, hand_lm = None, None
    if os.path.exists(POSE_MODEL_YOL):
        try:
            pose_opts = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=POSE_MODEL_YOL),
                running_mode=VisionRunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=0.75,
                min_pose_presence_confidence=0.75,
            )
            pose_lm = PoseLandmarker.create_from_options(pose_opts)
        except Exception:
            pose_lm = None
    if os.path.exists(HAND_MODEL_YOL):
        try:
            hand_opts = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_MODEL_YOL),
                running_mode=VisionRunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.75,
                min_hand_presence_confidence=0.75,
            )
            hand_lm = HandLandmarker.create_from_options(hand_opts)
        except Exception:
            hand_lm = None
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


def tam_gorsel_analiz_et(img_bgr, model_ai_q95, model_ai_q40, olasilik_ve_sure_fn):
    """Kirpma yapmadan tam gorseli (arka plan + govde + sahne) 224x224'e olcekleyip
    ai_q95, ai_q40, 2B FFT ve ELA ile analiz eder ve adim surelerini (ms) dondurur."""
    t_bas = time.perf_counter()
    tam_224 = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    p_q95, ms_q95 = olasilik_ve_sure_fn(model_ai_q95, tam_224)
    p_q40, ms_q40 = olasilik_ve_sure_fn(model_ai_q40, tam_224)

    t_sinyal = time.perf_counter()
    # ELA ve 8x8 JPEG blok izi orijinal cozunurluklu img_bgr uzerinde (resize oncesi) hesaplanir
    log_mag, radyal_profil, ela_harita, yf_oran, of_oran, ela_ort, ela_orta_oran, blok_orani = fft_ve_ela_hesapla(img_bgr)
    ms_fft_ela = (time.perf_counter() - t_sinyal) * 1000.0

    model_skor = 0.5 * p_q95 + 0.5 * p_q40
    # 2B FFT yuksek frekans ve ELA sinyali katkisi
    fft_skor = float(np.clip((yf_oran - 58.0) / 22.0, 0.0, 1.0))
    ela_skor = float(np.clip((ela_ort - 0.80) / 2.50, 0.0, 1.0))
    sinyal_skor = 0.70 * fft_skor + 0.30 * ela_skor

    tam_gorsel_skoru = float(np.clip(0.75 * model_skor + 0.25 * sinyal_skor, 0.0, 1.0))
    ms_toplam = (time.perf_counter() - t_bas) * 1000.0
    return {
        "tam_224": tam_224,
        "p_q95": float(p_q95),
        "p_q40": float(p_q40),
        "ms_model": float(ms_q95 + ms_q40),
        "ms_fft_ela": float(ms_fft_ela),
        "ms_toplam": float(ms_toplam),
        "yf_oran": float(yf_oran),
        "ela_ort": float(ela_ort),
        "blok_orani": float(blok_orani),
        "model_skor": float(model_skor),
        "sinyal_skor": float(sinyal_skor),
        "tam_gorsel_skoru": tam_gorsel_skoru,
        "log_mag": log_mag,
        "ela_harita": ela_harita,
    }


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
        "el_sayisi": 0,
        "ms_anatomi": float((time.perf_counter() - t0) * 1000.0),
        "durum": "%0,0 / Tespit Yok (Pasif)",
        "detaylar": [not_metni],
        "cizim_rgb": cizim_rgb,
    }


def anatomi_analiz_et(img_bgr, pose_lm, hand_lm):
    """MediaPipe Pose ve Hands ile omuz-kalca-govde oranlari, sol-sag uzuv simetrisi
    ve el/parmak oran tutarliligini inceleyerek [0, 1] arasinda Anatomik Anomali Skoru
    ve milisaniye (ms) cikarim suresini uretir."""
    t0 = time.perf_counter()
    rgb_arr = _bgr_to_rgb_uint8(img_bgr)
    h, w = rgb_arr.shape[:2]
    cizim_rgb = rgb_arr.copy()

    if pose_lm is None and hand_lm is None:
        return _pasif_anatomi_sonuc(
            cizim_rgb, t0, "MediaPipe anatomi modelleri pasif — anatomi katmanı devre dışı (%0 ağırlık)."
        )

    try:
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_arr, dtype=np.uint8),
        )
    except Exception:
        return _pasif_anatomi_sonuc(
            cizim_rgb, t0, "MediaPipe görüntü sarmalama uyumsuzluğu — anatomi katmanı güvenli pasif (%0 ağırlık)."
        )

    alt_skorlar = []
    detaylar = []
    pose_bulundu = False
    el_sayisi = 0

    # 1) POSE (Govde ve Uzuv Oranlari — siki gorunurluk dogrulamasi)
    if pose_lm is not None:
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
                )

            temel_eklemler = (11, 12, 13, 14, 23, 24)  # omuz, dirsek, kalca
            ana_govde_eklemler = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
            ort_temel_vis = float(np.mean([pt(idx)[2] for idx in temel_eklemler]))
            gorunur_eklem_sayisi = sum(1 for idx in ana_govde_eklemler if pt(idx)[2] >= 0.70)

            if ort_temel_vis >= 0.70 and gorunur_eklem_sayisi >= 6:
                pose_bulundu = True
                baglantilar = [
                    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)
                ]
                for i1, i2 in baglantilar:
                    p1, p2 = pt(i1), pt(i2)
                    if p1[2] >= 0.65 and p2[2] >= 0.65:
                        cv2.line(cizim_rgb, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 230, 118), 2)
                for idx in (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                    p = pt(idx)
                    if p[2] >= 0.65:
                        cv2.circle(cizim_rgb, (int(p[0]), int(p[1])), 4, (255, 82, 82), -1)

                l_sh, r_sh = pt(11), pt(12)
                l_el, r_el = pt(13), pt(14)
                l_wr, r_wr = pt(15), pt(16)
                l_hp, r_hp = pt(23), pt(24)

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
                    if l_sh[2] >= 0.65 and l_el[2] >= 0.65 and r_sh[2] >= 0.65 and r_el[2] >= 0.65:
                        kol_z_fark = abs(abs(l_el[3] - l_sh[3]) - abs(r_el[3] - r_sh[3]))
                        sol_ust_kol = _mesafe(l_sh, l_el)
                        sag_ust_kol = _mesafe(r_sh, r_el)
                        if max(sol_ust_kol, sag_ust_kol) > 10.0 and kol_z_fark <= 0.16:
                            fark_ust = abs(sol_ust_kol - sag_ust_kol) / max(sol_ust_kol, sag_ust_kol)
                            s_uk = _aralik_anomali(fark_ust, 0.0, 0.32, 0.35)
                            alt_skorlar.append(s_uk)
                            detaylar.append(f"Sol–Sağ üst kol farkı: %{fark_ust*100:.1f} (anomali: %{s_uk*100:.0f})")

                    # c) Sol - Sag On Kol (Forearm) Simetrisi (derinlik perspektif korumali)
                    if l_el[2] >= 0.65 and l_wr[2] >= 0.65 and r_el[2] >= 0.65 and r_wr[2] >= 0.65:
                        onkol_z_fark = abs(abs(l_wr[3] - l_el[3]) - abs(r_wr[3] - r_el[3]))
                        sol_on_kol = _mesafe(l_el, l_wr)
                        sag_on_kol = _mesafe(r_el, r_wr)
                        if max(sol_on_kol, sag_on_kol) > 10.0 and onkol_z_fark <= 0.16:
                            fark_on = abs(sol_on_kol - sag_on_kol) / max(sol_on_kol, sag_on_kol)
                            s_ok2 = _aralik_anomali(fark_on, 0.0, 0.35, 0.35)
                            alt_skorlar.append(s_ok2)
                            detaylar.append(f"Sol–Sağ ön kol farkı: %{fark_on*100:.1f} (anomali: %{s_ok2*100:.0f})")

    # 2) HANDS (El ve Parmak Oran Tutarliligi — el guveni >= 0.75 + yumruk/bukulu parmak filtresi)
    if hand_lm is not None:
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
                if h_score < 0.75:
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

    ms_anatomi = (time.perf_counter() - t0) * 1000.0
    has_anatomy = bool(pose_bulundu or el_sayisi > 0)
    if has_anatomy and alt_skorlar:
        anatomi_skoru = float(np.clip(0.60 * max(alt_skorlar) + 0.40 * float(np.mean(alt_skorlar)), 0.0, 1.0))
        durum = f"Pose: {'Var' if pose_bulundu else 'Yok'} | El: {el_sayisi} adet ({len(alt_skorlar)} oran ölçüldü)"
    elif has_anatomy:
        anatomi_skoru = 0.0
        durum = f"Pose: {'Var' if pose_bulundu else 'Yok'} | El: {el_sayisi} adet (%0,0 anomali)"
    else:
        has_anatomy = False
        anatomi_skoru = 0.0
        durum = "%0,0 / Tespit Yok (Pasif)"
        detaylar.append("Geçerli insan gövdesi veya eli tespit edilmedi — anatomi katmanı pasif (%0 ağırlık).")

    return {
        "anatomi_skoru": anatomi_skoru,
        "has_anatomy": has_anatomy,
        "pose_bulundu": pose_bulundu,
        "el_sayisi": el_sayisi,
        "ms_anatomi": float(ms_anatomi),
        "durum": durum,
        "detaylar": detaylar,
        "cizim_rgb": cizim_rgb,
    }
