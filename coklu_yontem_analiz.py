r"""Frekans (2B FFT), Hata Seviyesi Analizi (ELA) ve Coklu XAI (Grad-CAM, Grad-CAM++, Saliency, Occlusion) nicel + gorsel analizi.
Streamlit Community Cloud (~1 GB RAM) uyumlulugu icin agir HuggingFace Transformers / CLIP model yuklemeleri tamamen devre disidir (Bulut Hafif Modu: Pasif)."""
import csv, gc, glob, os, cv2, numpy as np, torch
from ortak import KOK, MEAN, MODEL_DIR, SONUC, STD, model_olustur, seed_ayarla

cihaz = 'cuda' if torch.cuda.is_available() else 'cpu'
BULUT_HAFIF_MOD_DURUM = "Bulut Hafif Modu: Pasif"


def model_yukle(k, seed=42):
    sfx = '' if seed == 42 else f'_s{seed}'
    m = model_olustur(False)
    m.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'mobilenetv3s_{k}{sfx}.pth'), map_location='cpu'))
    return m.to(cihaz).eval()


# --- BOLUM 1: 2B FFT SPEKTRUM VE ELA (HATA SEVIYESI ANALIZI) ---
PENCERE = np.outer(np.hanning(224), np.hanning(224)).astype(np.float32)
YY, XX = np.ogrid[:224, :224]
RR = np.sqrt((YY - 112) ** 2 + (XX - 112) ** 2)
MASKE_ORTA_FREK = (RR >= 12) & (RR < 40)
MASKE_YUKSEK_FREK = (RR >= 40) & (RR <= 112)
MASKE_TUM_AC = (RR >= 4) & (RR <= 112)


def fft_ve_ela_hesapla(img_bgr):
    # 1) ELA (JPEG Q=90 yeniden sikistirma) ve 8x8 blok izi:
    #    Orijinal cozunurlukteki kare uzerinde (224x224'e kucultmeden ONCE) hesaplanir;
    #    boylece ozgun 8x8 JPEG DCT blok izgarasi yeniden boyutlandirma ile bozulmaz.
    h0, w0 = img_bgr.shape[:2]
    ok, buf = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    jpg90 = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    ela_ham = np.abs(img_bgr.astype(np.float32) - jpg90.astype(np.float32)).mean(axis=2)
    ela_ort = float(ela_ham.mean())
    ela_harita = (
        ela_ham
        if (h0 == 224 and w0 == 224)
        else cv2.resize(ela_ham, (224, 224), interpolation=cv2.INTER_AREA)
    )
    ela_orta_oran = float(ela_harita[36:188, 36:188].sum() / (ela_harita.sum() + 1e-8) * 100.0)

    # 8x8 blok sinirindaki gradyan / blok ici gradyan orani (orijinal cozunurlukte)
    if h0 >= 16 and w0 >= 16:
        yatay_fark = np.abs(np.diff(img_bgr.astype(np.float32), axis=1)).mean(axis=(0, 2))
        dikey_fark = np.abs(np.diff(img_bgr.astype(np.float32), axis=0)).mean(axis=(1, 2))
        sinir_x = [i for i in range(7, w0 - 1, 8)]
        ic_x = [i for i in range(w0 - 1) if (i % 8) != 7]
        sinir_y = [i for i in range(7, h0 - 1, 8)]
        ic_y = [i for i in range(h0 - 1) if (i % 8) != 7]
        blok_orani = float(
            (yatay_fark[sinir_x].mean() + dikey_fark[sinir_y].mean())
            / (yatay_fark[ic_x].mean() + dikey_fark[ic_y].mean() + 1e-8)
        )
    else:
        blok_orani = 1.0

    # 2) 2B FFT log-genlik spektrumu (224x224 Hanning penceresiyle)
    img_224 = (
        img_bgr
        if (h0 == 224 and w0 == 224)
        else cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    )
    gri = cv2.cvtColor(img_224, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gri = (gri - gri.mean()) * PENCERE
    fshift = np.fft.fftshift(np.fft.fft2(gri))
    log_mag = np.log1p(np.abs(fshift)).astype(np.float32)
    toplam_ac = float(log_mag[MASKE_TUM_AC].sum() + 1e-8)
    yf_oran = float(log_mag[MASKE_YUKSEK_FREK].sum() / toplam_ac * 100.0)
    of_oran = float(log_mag[MASKE_ORTA_FREK].sum() / toplam_ac * 100.0)

    # Radyal 1B profil (r = 1..100)
    r_int = np.clip(RR.astype(np.int32), 0, 111)
    radyal_toplam = np.bincount(r_int.ravel(), weights=log_mag.ravel(), minlength=112)[:100]
    radyal_adet = np.maximum(np.bincount(r_int.ravel(), minlength=112)[:100], 1)
    radyal_profil = radyal_toplam / radyal_adet

    return log_mag, radyal_profil, ela_harita, yf_oran, of_oran, ela_ort, ela_orta_oran, blok_orani


# --- BOLUM 2: COKLU XAI (Grad-CAM, Grad-CAM++, Saliency, Occlusion) ---
def orta_kutu_orani(harita_224):
    h = np.maximum(harita_224, 0.0)
    return float(h[36:188, 36:188].sum() / (h.sum() + 1e-8) * 100.0)


def xai_grad_haritalari(model, img_bgr, hedef):
    model_cihaz = next(model.parameters()).device
    act, grad = [], []

    def kanca(modul, girdi, cikti):
        act.append(cikti)
        cikti.register_hook(lambda g: grad.append(g))

    h = model.features[-1].register_forward_hook(kanca)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1))).unsqueeze(0).to(model_cihaz).requires_grad_(True)
    model.zero_grad()
    out = model(x)
    skor = out[0, hedef]
    skor.backward()
    h.remove()

    a = act[0].detach()[0]   # (C, 7, 7)
    g = grad[0].detach()[0]  # (C, 7, 7)

    # 1) Standart Grad-CAM (Selvaraju vd., 2017)
    w_gc = g.mean(dim=(1, 2), keepdim=True)
    cam_gc = torch.relu((w_gc * a).sum(dim=0)).cpu().numpy()
    cam_gc_224 = cv2.resize(cam_gc, (224, 224))

    # 2) Grad-CAM++ (Chattopadhyay vd., 2018)
    g2 = g ** 2
    g3 = g ** 3
    payda = 2.0 * g2 + (a * g3).sum(dim=(1, 2), keepdim=True) + 1e-7
    alpha = g2 / payda
    w_gcpp = (alpha * torch.relu(g)).sum(dim=(1, 2), keepdim=True)
    cam_gcpp = torch.relu((w_gcpp * a).sum(dim=0)).cpu().numpy()
    cam_gcpp_224 = cv2.resize(cam_gcpp, (224, 224))

    # 3) Input Gradient Saliency (Simonyan vd., 2014)
    sal = x.grad.detach()[0].abs().max(dim=0)[0].cpu().numpy()
    sal_224 = cv2.GaussianBlur(sal, (15, 15), 0)

    p_hedef = torch.softmax(out.detach(), 1)[0, hedef].item()
    p_fake = torch.softmax(out.detach(), 1)[0, 1].item()
    del x, out, a, g, act, grad
    gc.collect()
    return cam_gc_224, cam_gcpp_224, sal_224, p_hedef, p_fake


def xai_occlusion_haritasi(model, img_bgr, hedef, yama=32, adim=16):
    model_cihaz = next(model.parameters()).device
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm_img = ((rgb - MEAN) / STD).transpose(2, 0, 1)
    x0 = torch.from_numpy(np.ascontiguousarray(norm_img)).unsqueeze(0).to(model_cihaz)
    with torch.no_grad():
        p0 = torch.softmax(model(x0), 1)[0, hedef].item()
    del x0

    konumlar = []
    yamali_liste = []
    for y in range(0, 224 - yama + 1, adim):
        for x in range(0, 224 - yama + 1, adim):
            kopya = norm_img.copy()
            kopya[:, y:y + yama, x:x + yama] = 0.0  # ImageNet ortalamasi ile ortme
            yamali_liste.append(kopya)
            konumlar.append((y, x))

    # Bulut (~1 GB RAM) uyumlulugu icin 32'li parcalar halinde cikarim + gc.collect()
    p_parcalar = []
    with torch.no_grad():
        for i in range(0, len(yamali_liste), 32):
            parca = torch.from_numpy(np.stack(yamali_liste[i:i + 32], axis=0)).to(model_cihaz)
            p_parcalar.append(torch.softmax(model(parca), 1)[:, hedef].cpu().numpy())
            del parca
    p_yamali = np.concatenate(p_parcalar, axis=0)
    del yamali_liste, p_parcalar
    gc.collect()

    dusus = np.maximum(0.0, p0 - p_yamali)
    occ_harita = np.zeros((224, 224), dtype=np.float32)
    sayac = np.zeros((224, 224), dtype=np.float32)
    for (y, x), d in zip(konumlar, dusus):
        occ_harita[y:y + yama, x:x + yama] += float(d)
        sayac[y:y + yama, x:x + yama] += 1.0
    occ_harita /= np.maximum(sayac, 1.0)
    return occ_harita


def isi_bindir(img_bgr, harita):
    m = (harita - harita.min()) / (harita.max() - harita.min() + 1e-8)
    renk = cv2.applyColorMap(np.uint8(255 * m), cv2.COLORMAP_JET)
    birlesik = cv2.addWeighted(img_bgr, 0.55, renk, 0.45, 0)
    cv2.rectangle(birlesik, (36, 36), (188, 188), (255, 255, 255), 1)
    return birlesik


if __name__ == '__main__':
    os.makedirs(os.path.join(SONUC, 'gradcam'), exist_ok=True)
    seed_ayarla(42)
    print('=== 1) FREKANS (2B FFT) VE ELA ANALIZI BASLIYOR ===')
    fe_satirlar = [[
        'kalite', 'sinif', 'n',
        'fft_yuksek_frek_yuzde_ort', 'fft_yuksek_frek_yuzde_std',
        'fft_orta_frek_yuzde_ort',
        'ela_ort_fark', 'ela_orta_kutu_yuzde_ort',
        'blok_8x8_iz_orani_ort',
    ]]
    ort_spektrum = {}
    ort_radyal = {}
    ort_ela = {}

    for tk in ('c23', 'c40'):
        for sinif in ('real', 'fake'):
            dosyalar = sorted(glob.glob(os.path.join(KOK, 'test', tk, sinif, '*.png')))
            yf_list, of_list, ela_ort_list, ela_orta_list, blok_list = [], [], [], [], []
            sp_top = np.zeros((224, 224), dtype=np.float64)
            rad_top = np.zeros(100, dtype=np.float64)
            ela_top = np.zeros((224, 224), dtype=np.float64)
            for f in dosyalar:
                img = cv2.imread(f)
                lm, rad, eh, yf, of, eo, eok, bo = fft_ve_ela_hesapla(img)
                sp_top += lm
                rad_top += rad
                ela_top += eh
                yf_list.append(yf); of_list.append(of)
                ela_ort_list.append(eo); ela_orta_list.append(eok); blok_list.append(bo)
            n = len(dosyalar)
            ort_spektrum[(tk, sinif)] = (sp_top / n).astype(np.float32)
            ort_radyal[(tk, sinif)] = (rad_top / n).astype(np.float32)
            ort_ela[(tk, sinif)] = (ela_top / n).astype(np.float32)
            satir = [
                tk, sinif, n,
                round(float(np.mean(yf_list)), 2),
                round(float(np.std(yf_list, ddof=1)), 2),
                round(float(np.mean(of_list)), 2),
                round(float(np.mean(ela_ort_list)), 3),
                round(float(np.mean(ela_orta_list)), 2),
                round(float(np.mean(blok_list)), 3),
            ]
            fe_satirlar.append(satir)
            print(f"{tk} {sinif:4} (n={n}) | FFT_YF=%{satir[3]:.2f}±{satir[4]:.2f} | ELA_ort={satir[6]:.3f} ELA_orta=%{satir[7]:.2f} | 8x8_blok={satir[8]:.3f}")

    with open(os.path.join(SONUC, 'frekans_ela_ozet.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(fe_satirlar)

    print('\n=== 2) COKLU XAI (Grad-CAM, Grad-CAM++, Saliency, Occlusion) BASLIYOR ===')
    xai_satirlar = [[
        'model_egitim', 'test_kalite', 'sinif', 'n_grad', 'n_occ',
        'gradcam_orta_yuzde', 'gradcampp_orta_yuzde',
        'saliency_orta_yuzde', 'occlusion_orta_yuzde',
        'gc_gcpp_korelasyon',
    ]]

    modeller = {k: model_yukle(k, 42) for k in ('c23', 'c40')}
    for mk in ('c23', 'c40'):
        m = modeller[mk]
        for tk in ('c23', 'c40'):
            for sinif, hedef in (('fake', 1), ('real', 0)):
                dosyalar = sorted(glob.glob(os.path.join(KOK, 'test', tk, sinif, '*.png')))
                # Occlusion için her videodan 2 kare (60 kare/koşul), grad yöntemleri için tüm 300 kare
                occ_indeksler = set(range(0, len(dosyalar), 5))
                gc_list, gcpp_list, sal_list, occ_list, kor_list = [], [], [], [], []
                for idx, f in enumerate(dosyalar):
                    img = cv2.imread(f)
                    gc, gcpp, sal, _, _ = xai_grad_haritalari(m, img, hedef)
                    gc_list.append(orta_kutu_orani(gc))
                    gcpp_list.append(orta_kutu_orani(gcpp))
                    sal_list.append(orta_kutu_orani(sal))
                    if gc.std() > 1e-6 and gcpp.std() > 1e-6:
                        kor_list.append(float(np.corrcoef(gc.ravel(), gcpp.ravel())[0, 1]))
                    if idx in occ_indeksler:
                        occ = xai_occlusion_haritasi(m, img, hedef)
                        occ_list.append(orta_kutu_orani(occ))
                satir = [
                    mk, tk, sinif, len(dosyalar), len(occ_list),
                    round(float(np.mean(gc_list)), 2),
                    round(float(np.mean(gcpp_list)), 2),
                    round(float(np.mean(sal_list)), 2),
                    round(float(np.mean(occ_list)), 2),
                    round(float(np.mean(kor_list)), 3),
                ]
                xai_satirlar.append(satir)
                print(f"{mk}->{tk} {sinif:4} | GC=%{satir[5]:.2f} GC++=%{satir[6]:.2f} Sal=%{satir[7]:.2f} Occ=%{satir[8]:.2f} | r(GC,GC++)={satir[9]:.3f}")

    with open(os.path.join(SONUC, 'coklu_xai_ozet.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(xai_satirlar)

    # --- BOLUM 3: GORSEL PANELLERIN URETILMESI ---
    # A) Frekans ve ELA karsilastirma paneli
    ornek_ad = os.path.basename(sorted(glob.glob(os.path.join(KOK, 'test', 'c23', 'fake', '*.png')))[12])
    ornek_real = os.path.basename(sorted(glob.glob(os.path.join(KOK, 'test', 'c23', 'real', '*.png')))[12])
    paneller = []
    for baslik, tk, sinif, ad in (
        ('c23 Gercek', 'c23', 'real', ornek_real),
        ('c23 Sahte (Deepfake)', 'c23', 'fake', ornek_ad),
        ('c40 Gercek', 'c40', 'real', ornek_real),
        ('c40 Sahte (Deepfake)', 'c40', 'fake', ornek_ad),
    ):
        img = cv2.imread(os.path.join(KOK, 'test', tk, sinif, ad))
        lm, _, eh, yf, _, eo, eok, bo = fft_ve_ela_hesapla(img)
        sp_gorsel = cv2.applyColorMap(
            np.uint8(255 * (lm - lm.min()) / (lm.max() - lm.min() + 1e-8)), cv2.COLORMAP_INFERNO
        )
        cv2.circle(sp_gorsel, (112, 112), 40, (255, 255, 255), 1)
        ela_norm = np.clip(eh * 12.0, 0, 255).astype(np.uint8)
        ela_gorsel = cv2.applyColorMap(ela_norm, cv2.COLORMAP_HOT)
        cv2.rectangle(ela_gorsel, (36, 36), (188, 188), (255, 255, 255), 1)

        ort_sp = ort_spektrum[(tk, sinif)]
        ort_sp_g = cv2.applyColorMap(
            np.uint8(255 * (ort_sp - ort_sp.min()) / (ort_sp.max() - ort_sp.min() + 1e-8)), cv2.COLORMAP_INFERNO
        )
        cv2.circle(ort_sp_g, (112, 112), 40, (255, 255, 255), 1)

        satir_img = np.hstack([img, ela_gorsel, sp_gorsel, ort_sp_g])
        ust_bant = np.full((34, satir_img.shape[1], 3), 245, dtype=np.uint8)
        metin = f"{baslik} | Ornek Kare   |   ELA (Q=90, orta=%{eok:.1f}, blok={bo:.2f})   |   Ornek 2B FFT (YF=%{yf:.1f})   |   300 Kare Ortalama 2B FFT"
        cv2.putText(ust_bant, metin, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 1, cv2.LINE_AA)
        paneller.append(np.vstack([ust_bant, satir_img]))

    frek_panel = np.vstack(paneller)
    cv2.imwrite(os.path.join(SONUC, 'gradcam', 'frekans_ela_karsilastirma.png'), frek_panel)

    # B) Coklu XAI karsilastirma paneli (Ornek sahte kare uzerinde 4 XAI yontemi)
    xai_paneller = []
    for mk in ('c23', 'c40'):
        for tk in ('c23', 'c40'):
            img = cv2.imread(os.path.join(KOK, 'test', tk, 'fake', ornek_ad))
            gc, gcpp, sal, _, pf = xai_grad_haritalari(modeller[mk], img, 1)
            occ = xai_occlusion_haritasi(modeller[mk], img, 1)
            satir_img = np.hstack([
                img,
                isi_bindir(img, gc),
                isi_bindir(img, gcpp),
                isi_bindir(img, sal),
                isi_bindir(img, occ),
            ])
            ust_bant = np.full((34, satir_img.shape[1], 3), 245, dtype=np.uint8)
            metin = (
                f"Model: {mk} -> Test: {tk} (P(fake)={pf:.2f}) | Orijinal | "
                f"Grad-CAM (%{orta_kutu_orani(gc):.1f}) | Grad-CAM++ (%{orta_kutu_orani(gcpp):.1f}) | "
                f"Saliency (%{orta_kutu_orani(sal):.1f}) | Occlusion (%{orta_kutu_orani(occ):.1f})"
            )
            cv2.putText(ust_bant, metin, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
            xai_paneller.append(np.vstack([ust_bant, satir_img]))

    coklu_xai_panel = np.vstack(xai_paneller)
    cv2.imwrite(os.path.join(SONUC, 'gradcam', 'coklu_xai_karsilastirma.png'), coklu_xai_panel)
    print('TAMAM: frekans_ela_ozet.csv, coklu_xai_ozet.csv ve gorsel paneller uretildi.')
