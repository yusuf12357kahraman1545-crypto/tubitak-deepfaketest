"""
Özgün Yüzsüz Sahne / Arka Plan AI Tespit Mimarisi (SahneHibritAg)

%100 sıfırdan saf PyTorch (nn.Module) ile tasarlanmıştır; herhangi bir hazır
omurga (MobileNet, ResNet, EfficientNet, torchvision.models vb.) kullanmaz.

Bileşenler:
- Sabit SRM (Steganalysis Rich Model) yüksek geçiren 5x5 gürültü kalıntısı
  çekirdekleri (non-trainable buffer, 3 temel SRM çekirdeği x 3 RGB kanalı = 9 kanal).
- SRMRGBDali: SRM gürültü kalıntısı + RGB paralel girişi, ardından hafif
  Depthwise Separable Conv + BatchNorm + SiLU + SE + Residual blokları ve GAP.
- SinyalFFTELADali: 2B FFT log-genlik spektrumu (1 kanal) + Q=90 ELA (Error
  Level Analysis) haritası (1 kanal) + sabit radyal frekans haritası (1 kanal)
  birleşimini işleyen ikinci hafif CNN dalı.
- SahneKapiliDikkatFuzyonu: Doku yoğunluğu ve sıkıştırma durumuna göre iki dalın
  katkısını örnek bazında dinamik ağırlıklandıran (gate_srm_rgb + gate_sinyal = 1)
  öğrenilebilir kapı mekanizması.
- SahneHibritAg: Uçtan uca 2 sınıflı (real=0, fake=1) sahne AI tespit ağı (< 5 MB).

Dışa Aktarılan Yardımcı Fonksiyonlar:
- ela_haritasi_hesapla(img_bgr, kalite=90, boyut=224) -> np.ndarray (224x224 float32 [0, 1])
- fft_haritasi_hesapla(img_bgr, boyut=224) -> np.ndarray (224x224 float32)
- rgb_to_fft_tensor(x_rgb, denormalize=True) -> torch.Tensor (GPU AMP-güvenli)
- sinyal_tensoru_hazirla(img_bgr, kalite=90, boyut=224, batch_ekle=False) -> (x_rgb, x_ela, x_fft)
- sahne_hibrit_olustur(num_classes=2, dropout=0.25) -> SahneHibritAg
- sahne_model_ozeti(model) -> dict
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ortak.py ve hibrit_model.py ile birebir uyumlu sabitler
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
ETIKET: Dict[str, int] = {"real": 0, "fake": 1}

# ELA log-ölçek normalizasyonu için üst referans (fark ~0..40 aralığında yüksek çözünürlük)
_ELA_LOG_PAYDA: float = math.log1p(40.0)


def _boyutlandir_bgr(img_bgr: np.ndarray, boyut: int = 224) -> np.ndarray:
    """BGR görüntüyü en-boy oranından bağımsız hedef (boyut x boyut) uint8 forma getirir."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(
            f"img_bgr (H, W, 3) biçiminde BGR görüntüsü olmalıdır; gelen şekil: "
            f"{None if img_bgr is None else img_bgr.shape}"
        )
    h, w = img_bgr.shape[:2]
    if h == boyut and w == boyut:
        out = img_bgr
    else:
        interp = cv2.INTER_AREA if (h > boyut or w > boyut) else cv2.INTER_LINEAR
        out = cv2.resize(img_bgr, (boyut, boyut), interpolation=interp)
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def ela_haritasi_hesapla(
    img_bgr: np.ndarray,
    kalite: int = 90,
    boyut: int = 224,
) -> np.ndarray:
    """
    OpenCV JPEG yeniden sıkıştırma (varsayılan Q=90) tabanlı ELA (Error Level Analysis)
    haritası üretir.

    Logaritmik sıkıştırma (`log1p(fark) / log1p(40.0)`) kullanarak hem düşük seviyeli
    JPEG kalıntılarında (0..5) yüksek dinamik aralık hem de mutlak sıkıştırma seviyesi
    farklarını koruyan [0, 1] aralığında kararlı bir harita üretir.

    Parametreler:
        img_bgr: (H, W, 3) uint8 OpenCV BGR görüntüsü.
        kalite: Yeniden sıkıştırma JPEG kalitesi (varsayılan 90).
        boyut: Çıktı kenar uzunluğu (varsayılan 224).

    Dönüş:
        `(boyut, boyut)` biçimli `np.float32` dizi, değer aralığı `[0.0, 1.0]`.
    """
    img_224 = _boyutlandir_bgr(img_bgr, boyut=boyut)
    ok, buf = cv2.imencode(".jpg", img_224, [int(cv2.IMWRITE_JPEG_QUALITY), int(kalite)])
    if not ok:
        raise RuntimeError("ELA hesaplaması sırasında JPEG kodlama başarısız oldu.")
    jpg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if jpg is None:
        raise RuntimeError("ELA hesaplaması sırasında JPEG çözme başarısız oldu.")

    fark = np.abs(img_224.astype(np.float32) - jpg.astype(np.float32)).mean(axis=2)
    ela = np.log1p(fark) / _ELA_LOG_PAYDA
    return np.clip(ela, 0.0, 1.0).astype(np.float32, copy=False)


def fft_haritasi_hesapla(
    img_bgr: np.ndarray,
    boyut: int = 224,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    BGR görüntüden 2B FFT log-genlik spektrumu hesaplar (`rgb_to_fft_tensor` ile uyumlu).

    Parametreler:
        img_bgr: (H, W, 3) uint8 OpenCV BGR görüntüsü.
        boyut: Çıktı kenar uzunluğu (varsayılan 224).
        eps: Sayısal kararlılık sabiti.

    Dönüş:
        `(boyut, boyut)` biçimli z-skoru normalize `np.float32` 2B FFT spektrumu.
    """
    img_224 = _boyutlandir_bgr(img_bgr, boyut=boyut)
    rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    luma_centered = luma - float(luma.mean())

    fft_complex = np.fft.fft2(luma_centered, norm="ortho")
    fft_shifted = np.fft.fftshift(fft_complex)
    magnitude = np.sqrt(fft_shifted.real ** 2 + fft_shifted.imag ** 2 + 1e-8)
    log_spec = np.log1p(magnitude).astype(np.float32)

    mean = float(log_spec.mean())
    std = max(float(log_spec.std()), eps)
    return ((log_spec - mean) / std).astype(np.float32, copy=False)


def rgb_to_fft_tensor(
    x_rgb: torch.Tensor,
    denormalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    RGB tensöründen GPU üzerinde FP32 AMP-güvenli ve diferansiyellenebilir
    2B FFT log-genlik spektrumu üretir.

    Parametreler:
        x_rgb: `(B, 3, H, W)` veya `(3, H, W)` boyutlu RGB tensörü.
        denormalize: Girdi ImageNet MEAN/STD ile normalize edilmişse `True`.
        eps: Sayısal kararlılık sabiti.

    Dönüş:
        `(B, 1, H, W)` (girdi 3B ise `(1, H, W)`) boyutlu `float32` 2B FFT tensörü.
    """
    tek_ornek = x_rgb.ndim == 3
    if tek_ornek:
        x = x_rgb.unsqueeze(0)
    elif x_rgb.ndim == 4:
        x = x_rgb
    else:
        raise ValueError(
            f"x_rgb (B, 3, H, W) veya (3, H, W) biçiminde olmalıdır; gelen şekil: {tuple(x_rgb.shape)}"
        )

    if x.shape[1] != 3:
        raise ValueError(f"x_rgb 3 kanallı (RGB) olmalıdır; gelen kanal sayısı: {x.shape[1]}")

    device_type = x.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x_f32 = x.float()
        if denormalize:
            mean = x_f32.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = x_f32.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            x_img = x_f32 * std + mean
        else:
            x_img = x_f32

        luma = (
            0.299 * x_img[:, 0:1, :, :]
            + 0.587 * x_img[:, 1:2, :, :]
            + 0.114 * x_img[:, 2:3, :, :]
        )
        luma_centered = luma - luma.mean(dim=(-2, -1), keepdim=True)

        fft_complex = torch.fft.fft2(luma_centered, norm="ortho")
        fft_shifted = torch.fft.fftshift(fft_complex, dim=(-2, -1))
        magnitude = torch.sqrt(
            fft_shifted.real.pow(2) + fft_shifted.imag.pow(2) + 1e-8
        )
        log_spec = torch.log1p(magnitude)

        spec_mean = log_spec.mean(dim=(-2, -1), keepdim=True)
        spec_std = log_spec.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(eps)
        spec_norm = (log_spec - spec_mean) / spec_std

    return spec_norm.squeeze(0) if tek_ornek else spec_norm


def rgb_to_ela_fallback_tensor(
    x_rgb: torch.Tensor,
    denormalize: bool = True,
) -> torch.Tensor:
    """
    `x_ela` dışarıdan verilmediğinde (dummy / fallback çağrılarında) RGB tensöründen
    yüksek geçiren yerel fark yaklaşımıyla `[0, 1]` aralığında ELA vekili üretir.
    Gerçek eğitim ve çıkarımda `ela_haritasi_hesapla` (Q=90 JPEG) kullanılması önerilir.
    """
    tek_ornek = x_rgb.ndim == 3
    x = x_rgb.unsqueeze(0) if tek_ornek else x_rgb

    device_type = x.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x_f32 = x.float()
        if denormalize:
            mean = x_f32.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = x_f32.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            x_img = (x_f32 * std + mean).clamp(0.0, 1.0)
        else:
            x_img = x_f32.clamp(0.0, 1.0)

        # 3x3 alçak geçiren yumuşatma ile yüksek frekanslı sıkıştırma/kenar kalıntı yaklaşımı
        yumusak = F.avg_pool2d(x_img, kernel_size=3, stride=1, padding=1)
        fark_255 = (x_img - yumusak).abs().mean(dim=1, keepdim=True) * 255.0
        ela_approx = (torch.log1p(fark_255) / _ELA_LOG_PAYDA).clamp(0.0, 1.0)

    return ela_approx.squeeze(0) if tek_ornek else ela_approx


def sinyal_tensoru_hazirla(
    img_bgr: np.ndarray,
    kalite: int = 90,
    boyut: int = 224,
    batch_ekle: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    OpenCV BGR görüntüsünden `SahneHibritAg` için üç hazır tensörü tek adımda üretir:
      1. `x_rgb`: ImageNet-normalize `(3, 224, 224)` float32 RGB tensörü.
      2. `x_ela`: Q=90 gerçek ELA `(1, 224, 224)` float32 `[0, 1]` tensörü.
      3. `x_fft`: 2B FFT log-genlik `(1, 224, 224)` float32 z-skoru tensörü.

    Parametreler:
        img_bgr: OpenCV BGR görüntüsü `(H, W, 3)`.
        kalite: ELA JPEG yeniden sıkıştırma kalitesi (varsayılan 90).
        boyut: Hedef kenar boyutu (varsayılan 224).
        batch_ekle: `True` ise başa batch boyutu ekler (`(1, C, H, W)`).

    Dönüş:
        `(x_rgb, x_ela, x_fft)` üçlüsü (`torch.float32`).
    """
    img_224 = _boyutlandir_bgr(img_bgr, boyut=boyut)

    rgb = cv2.cvtColor(img_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    rgb_norm = np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1))

    ela_map = ela_haritasi_hesapla(img_224, kalite=kalite, boyut=boyut)
    fft_map = fft_haritasi_hesapla(img_224, boyut=boyut)

    x_rgb = torch.from_numpy(rgb_norm)
    x_ela = torch.from_numpy(np.ascontiguousarray(ela_map)).unsqueeze(0)
    x_fft = torch.from_numpy(np.ascontiguousarray(fft_map)).unsqueeze(0)

    if batch_ekle:
        x_rgb = x_rgb.unsqueeze(0)
        x_ela = x_ela.unsqueeze(0)
        x_fft = x_fft.unsqueeze(0)

    return x_rgb, x_ela, x_fft


class SEBlok(nn.Module):
    """Hafif Squeeze-and-Excitation (kanal dikkat) bloğu."""

    def __init__(self, kanallar: int, indirgeme: int = 4, min_gizli: int = 8) -> None:
        super().__init__()
        gizli = max(kanallar // indirgeme, min_gizli)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(kanallar, gizli, kernel_size=1, bias=True)
        self.akt = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(gizli, kanallar, kernel_size=1, bias=True)
        self.kapi = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.havuz(x)
        w = self.akt(self.fc1(w))
        w = self.kapi(self.fc2(w))
        return x * w


class DSConvBlok(nn.Module):
    """
    Sıfırdan Depthwise Separable Convolution bloğu:
      DWConv + BN + SiLU + PWConv + BN + SiLU + (SEBlok) + Residual Bağlantı.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_se: bool = True,
        se_indirgeme: int = 4,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2

        self.dw = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.se = SEBlok(out_ch, indirgeme=se_indirgeme) if use_se else nn.Identity()

        self.use_skip = use_skip
        if not use_skip:
            self.skip: Optional[nn.Module] = None
        elif stride == 1 and in_ch == out_ch:
            self.skip = nn.Identity()
        else:
            skip_katmanlari = []
            if stride > 1:
                skip_katmanlari.append(
                    nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=False)
                )
            skip_katmanlari.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                ]
            )
            self.skip = nn.Sequential(*skip_katmanlari)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.pw(self.dw(x)))
        if self.skip is not None:
            out = out + self.skip(x)
        return out


class SRMGurultuKatmani(nn.Module):
    """
    Sabit (non-trainable) 3 temel SRM (Steganalysis Rich Model) yüksek geçiren
    gürültü kalıntısı filtresi (Fridrich & Kodovský / Zhou vd. RGB-N standardı).

    Her RGB kanalına 3 sabit 5x5 çekirdek (groups=3) uygulanarak toplam 9 kanallı
    yüksek geçiren kamera/difüzyon gürültü kalıntısı haritası üretir.
    """

    def __init__(self, sinir: float = 3.0) -> None:
        super().__init__()
        self.sinir = float(sinir)

        # Çekirdek 1: 3x3 2. mertebe kenar/gürültü kalıntısı (5x5 sıfır dolgulu, /4)
        k1 = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, -1, 2, -1, 0],
                [0, 2, -4, 2, 0],
                [0, -1, 2, -1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ) / 4.0

        # Çekirdek 2: 5x5 Kare (KB) yüksek geçiren SRM kalıntısı (/12)
        k2 = np.array(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ],
            dtype=np.float32,
        ) / 12.0

        # Çekirdek 3: 1B 2. mertebe yatay-dikey çapraz fark kalıntısı (/2)
        k3 = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, -2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ) / 2.0

        # 3 RGB kanalı x 3 SRM çekirdeği -> (9, 1, 5, 5) sabit buffer
        temel = np.stack([k1, k2, k3], axis=0)  # (3, 5, 5)
        cekirdekler = np.concatenate([temel, temel, temel], axis=0)[:, None, :, :]  # (9, 1, 5, 5)
        self.register_buffer("srm_cekirdek", torch.from_numpy(cekirdekler.copy()))
        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.norm = nn.BatchNorm2d(9)

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        # ImageNet-normalize tensörü [0, 1] bandına yaklaştırıp SRM yüksek geçiren uygula
        mean = self.img_mean.to(dtype=x_rgb.dtype)
        std = self.img_std.to(dtype=x_rgb.dtype)
        x_img = x_rgb * std + mean

        w = self.srm_cekirdek.to(dtype=x_rgb.dtype)
        kalinti = F.conv2d(x_img, w, bias=None, stride=1, padding=2, groups=3)
        kalinti = kalinti.clamp(-self.sinir, self.sinir)
        return self.norm(kalinti)


class SRMRGBDali(nn.Module):
    """
    Dal A — SRM Gürültü Kalıntısı (9 kanal) + RGB (3 kanal) paralel girişli hafif CNN dalı.

    Doğal fotoğraf kamera sensörü gürültüsü ile difüzyon/AI pürüzsüzleştirme ve
    doku sentez izlerini uzamsal bağlamla birlikte çıkarır.
    """

    def __init__(self, embed_dim: int = 192) -> None:
        super().__init__()
        self.srm = SRMGurultuKatmani(sinir=3.0)

        # Paralel ilk katmanlar: 9 kanal SRM -> 20 kanal, 3 kanal RGB -> 20 kanal (toplam 40)
        self.srm_stem = nn.Sequential(
            nn.Conv2d(9, 20, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(inplace=True),
        )
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, 20, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(inplace=True),
        )
        # 112 -> 112 birleşim bloğu
        self.stem_birlesim = DSConvBlok(40, 40, kernel_size=3, stride=1, use_se=True, use_skip=True)

        # 112 -> 56
        self.asama1 = nn.Sequential(
            DSConvBlok(40, 64, kernel_size=3, stride=2, use_se=True, use_skip=True),
            DSConvBlok(64, 64, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        # 56 -> 28
        self.asama2 = nn.Sequential(
            DSConvBlok(64, 112, kernel_size=5, stride=2, use_se=True, use_skip=True),
            DSConvBlok(112, 112, kernel_size=3, stride=1, use_se=True, use_skip=True),
            DSConvBlok(112, 112, kernel_size=5, stride=1, use_se=True, use_skip=True),
        )
        # 28 -> 14
        self.asama3 = nn.Sequential(
            DSConvBlok(112, 168, kernel_size=5, stride=2, use_se=True, use_skip=True),
            DSConvBlok(168, 168, kernel_size=3, stride=1, use_se=True, use_skip=True),
            DSConvBlok(168, 168, kernel_size=5, stride=1, use_se=True, use_skip=True),
        )
        # 14 -> 7
        self.asama4 = nn.Sequential(
            DSConvBlok(168, embed_dim, kernel_size=3, stride=2, use_se=True, use_skip=True),
            DSConvBlok(embed_dim, embed_dim, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

    def ozellik_haritasi(self, x_rgb: torch.Tensor) -> torch.Tensor:
        x_srm = self.srm(x_rgb)
        f_srm = self.srm_stem(x_srm)
        f_rgb = self.rgb_stem(x_rgb)
        x = torch.cat([f_srm, f_rgb], dim=1)
        x = self.stem_birlesim(x)
        x = self.asama1(x)
        x = self.asama2(x)
        x = self.asama3(x)
        x = self.asama4(x)
        return x

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        feat_map = self.ozellik_haritasi(x_rgb)
        return self.gap(feat_map).flatten(1)


class SinyalFFTELADali(nn.Module):
    """
    Dal B — 2B FFT Log-Genlik Spektrumu (1 kanal) + Q=90 ELA Haritası (1 kanal)
    + Sabit Radyal Frekans Haritası (1 kanal) birleşimini işleyen hafif CNN dalı.
    """

    def __init__(self, embed_dim: int = 192, ref_boyut: int = 224) -> None:
        super().__init__()
        self.register_buffer(
            "radyal_harita", self._radyal_harita_olustur(ref_boyut, ref_boyut)
        )

        # Girdi: [2B FFT (1 kanal), Q=90 ELA (1 kanal), Radyal harita (1 kanal)] = 3 kanal
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        # 112 -> 56
        self.asama1 = nn.Sequential(
            DSConvBlok(24, 48, kernel_size=3, stride=2, use_se=True, use_skip=True),
            DSConvBlok(48, 48, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        # 56 -> 28
        self.asama2 = nn.Sequential(
            DSConvBlok(48, 96, kernel_size=5, stride=2, use_se=True, use_skip=True),
            DSConvBlok(96, 96, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        # 28 -> 14
        self.asama3 = nn.Sequential(
            DSConvBlok(96, 144, kernel_size=5, stride=2, use_se=True, use_skip=True),
            DSConvBlok(144, 144, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        # 14 -> 7
        self.asama4 = nn.Sequential(
            DSConvBlok(144, embed_dim, kernel_size=3, stride=2, use_se=True, use_skip=True),
            DSConvBlok(embed_dim, embed_dim, kernel_size=3, stride=1, use_se=True, use_skip=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

    @staticmethod
    def _radyal_harita_olustur(h: int, w: int) -> torch.Tensor:
        yy = torch.linspace(-1.0, 1.0, steps=h)
        xx = torch.linspace(-1.0, 1.0, steps=w)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
        r = torch.sqrt(grid_x.pow(2) + grid_y.pow(2)) / math.sqrt(2.0)
        return r.view(1, 1, h, w)

    def ozellik_haritasi(self, x_fft: torch.Tensor, x_ela: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x_fft.shape
        if x_ela.shape[-2] != h or x_ela.shape[-1] != w:
            x_ela = F.interpolate(x_ela, size=(h, w), mode="bilinear", align_corners=False)

        radyal = self.radyal_harita
        if radyal.shape[-2] != h or radyal.shape[-1] != w:
            radyal = F.interpolate(radyal, size=(h, w), mode="bilinear", align_corners=False)
        radyal = radyal.to(dtype=x_fft.dtype).expand(b, -1, -1, -1)

        x = torch.cat([x_fft, x_ela.to(dtype=x_fft.dtype), radyal], dim=1)
        x = self.stem(x)
        x = self.asama1(x)
        x = self.asama2(x)
        x = self.asama3(x)
        x = self.asama4(x)
        return x

    def forward(self, x_fft: torch.Tensor, x_ela: torch.Tensor) -> torch.Tensor:
        feat_map = self.ozellik_haritasi(x_fft, x_ela)
        return self.gap(feat_map).flatten(1)


class SahneKapiliDikkatFuzyonu(nn.Module):
    """
    Öğrenilebilir Kapılı Dikkat Füzyonu (Gated Attention Fusion).

    SRM+RGB (`f_srm_rgb`) ve Sinyal FFT+ELA (`f_sinyal`) temsil vektörlerini
    LayerNorm ile hizalar; sahnedeki doku yoğunluğu ve JPEG sıkıştırma düzeyine
    göre her örnek için (`gate_srm_rgb`, `gate_sinyal`; toplamları 1.0) kapı
    ağırlıklarını öğrenir.
    """

    def __init__(self, embed_dim: int = 192, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm_srm_rgb = nn.LayerNorm(embed_dim)
        self.norm_sinyal = nn.LayerNorm(embed_dim)

        gizli_kapi = max(embed_dim // 2, 64)
        self.kapi_agi = nn.Sequential(
            nn.Linear(embed_dim * 2, gizli_kapi),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(gizli_kapi, 2),
        )
        # Dengeli başlangıç: gate_srm_rgb = 0.50, gate_sinyal = 0.50
        nn.init.zeros_(self.kapi_agi[-1].weight)
        nn.init.zeros_(self.kapi_agi[-1].bias)

        self.fuzyon_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(
        self,
        f_srm_rgb: torch.Tensor,
        f_sinyal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        f_srm_n = self.norm_srm_rgb(f_srm_rgb)
        f_sin_n = self.norm_sinyal(f_sinyal)

        ortak = torch.cat([f_srm_n, f_sin_n], dim=1)
        kapi_logit = self.kapi_agi(ortak)
        kapi_agirliklari = F.softmax(kapi_logit, dim=-1)  # (B, 2): [:,0]=SRM+RGB, [:,1]=Sinyal

        gate_srm_rgb = kapi_agirliklari[:, 0:1]
        gate_sinyal = kapi_agirliklari[:, 1:2]

        f_srm_g = gate_srm_rgb * f_srm_n
        f_sin_g = gate_sinyal * f_sin_n

        kapili_birlesim = torch.cat([f_srm_g, f_sin_g], dim=1)
        f_fused = self.fuzyon_proj(kapili_birlesim) + (f_srm_g + f_sin_g)
        return f_fused, kapi_agirliklari


class SahneHibritAg(nn.Module):
    """
    Yüzsüz Sahne / Arka Plan AI Tespit Ağı:
      Dal A: SRM Yüksek Geçiren Gürültü Kalıntısı + RGB Uzamsal Dalı
      Dal B: 2B FFT Log-Genlik Spektrumu + Q=90 ELA Sinyal Dalı
      Füzyon: Öğrenilebilir Kapılı Dikkat Füzyonu (gate_srm_rgb + gate_sinyal = 1.0)
      Çıkış: 2 sınıf (real=0, fake=1), < 5 MB.

    Girdi:
        x_rgb: `(B, 3, 224, 224)` ImageNet-normalize RGB tensörü.
        x_ela: İsteğe bağlı `(B, 1, 224, 224)` (veya `(B, 3, 224, 224)` / `(B, 224, 224)`)
               Q=90 ELA haritası. `None` verilirse RGB yüksek geçiren yaklaşık fark kullanılır.
        x_fft: İsteğe bağlı `(B, 1, 224, 224)` (veya `(B, 224, 224)`) 2B FFT spektrumu.
               `None` verilirse GPU'da FP32 AMP-güvenli `rgb_to_fft_tensor(x_rgb)` hesaplanır.
        return_gates: `True` ise `(logits, gates)` döndürür (`gates[:,0]=gate_srm_rgb`,
                      `gates[:,1]=gate_sinyal`).
    """

    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.25,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout = dropout
        self.embed_dim = embed_dim

        self.srm_rgb_dal = SRMRGBDali(embed_dim=embed_dim)
        self.sinyal_dal = SinyalFFTELADali(embed_dim=embed_dim)
        self.fuzyon = SahneKapiliDikkatFuzyonu(embed_dim=embed_dim, dropout=dropout)
        self.siniflandirici = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes),
        )

        # Son forward geçişindeki ayrılmış (detached) (B, 2) kapı ağırlıkları
        self.son_kapi_agirliklari: Optional[torch.Tensor] = None

        self._agirliklari_baslat()

    def _agirliklari_baslat(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Kapı çıkış katmanını dengeli (0.50 / 0.50) başlangıç için sıfırla
        nn.init.zeros_(self.fuzyon.kapi_agi[-1].weight)
        nn.init.zeros_(self.fuzyon.kapi_agi[-1].bias)

    def kapi_ozeti(self) -> Optional[Dict[str, float]]:
        """Son ileri geçişteki ortalama SRM+RGB ve Sinyal (FFT+ELA) kapı ağırlıklarını döndürür."""
        if self.son_kapi_agirliklari is None:
            return None
        return {
            "gate_srm_rgb": float(self.son_kapi_agirliklari[:, 0].mean().item()),
            "gate_sinyal": float(self.son_kapi_agirliklari[:, 1].mean().item()),
        }

    @staticmethod
    def _tek_kanala_hizala(x: torch.Tensor, ad: str) -> torch.Tensor:
        if x.ndim == 3:
            return x.unsqueeze(1)
        if x.ndim == 4:
            if x.shape[1] == 1:
                return x
            if x.shape[1] == 3:
                return x.mean(dim=1, keepdim=True)
        raise ValueError(
            f"{ad} (B, 1, H, W), (B, 3, H, W) veya (B, H, W) biçiminde olmalıdır; "
            f"gelen şekil: {tuple(x.shape)}"
        )

    def forward(
        self,
        x_rgb: torch.Tensor,
        x_ela: Optional[torch.Tensor] = None,
        x_fft: Optional[torch.Tensor] = None,
        return_gates: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if x_fft is None:
            x_fft = rgb_to_fft_tensor(x_rgb, denormalize=True)
        else:
            x_fft = self._tek_kanala_hizala(x_fft, "x_fft")

        if x_ela is None:
            x_ela = rgb_to_ela_fallback_tensor(x_rgb, denormalize=True)
        else:
            x_ela = self._tek_kanala_hizala(x_ela, "x_ela")

        f_srm_rgb = self.srm_rgb_dal(x_rgb)
        hedef_dtype = f_srm_rgb.dtype
        f_sinyal = self.sinyal_dal(
            x_fft.to(device=x_rgb.device, dtype=hedef_dtype),
            x_ela.to(device=x_rgb.device, dtype=hedef_dtype),
        )

        f_fused, gates = self.fuzyon(f_srm_rgb, f_sinyal)
        self.son_kapi_agirliklari = gates.detach()

        logits = self.siniflandirici(f_fused)
        if return_gates:
            return logits, gates
        return logits


def sahne_hibrit_olustur(
    num_classes: int = 2,
    dropout: float = 0.25,
) -> SahneHibritAg:
    """Özgün Yüzsüz Sahne AI Tespit modelini (SahneHibritAg) oluşturan fabrika fonksiyonu."""
    return SahneHibritAg(num_classes=num_classes, dropout=dropout)


def sahne_model_ozeti(model: nn.Module) -> Dict[str, object]:
    """Modelin parametre sayısı, float32 boyut (MB) ve dal dağılımı özetini döndürür."""
    toplam_param = sum(p.numel() for p in model.parameters())
    egitilebilir_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buffer_sayisi = sum(b.numel() for b in model.buffers())

    param_bayt = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bayt = sum(b.numel() * b.element_size() for b in model.buffers())
    param_f32_mb = (toplam_param * 4) / (1024 ** 2)
    param_mb = param_bayt / (1024 ** 2)
    toplam_mb = (param_bayt + buffer_bayt) / (1024 ** 2)

    dal_param: Dict[str, int] = {}
    for ad in ("srm_rgb_dal", "sinyal_dal", "fuzyon", "siniflandirici"):
        alt = getattr(model, ad, None)
        if isinstance(alt, nn.Module):
            dal_param[ad] = sum(p.numel() for p in alt.parameters())

    return {
        "model_adi": model.__class__.__name__,
        "toplam_parametre": toplam_param,
        "egitilebilir_parametre": egitilebilir_param,
        "buffer_sayisi": buffer_sayisi,
        "parametre_f32_mb": round(param_f32_mb, 4),
        "parametre_mb": round(param_mb, 4),
        "toplam_mb": round(toplam_mb, 4),
        "dal_parametreleri": dal_param,
    }


def _birim_testi_calistir() -> None:
    """CPU ve (varsa) CUDA üzerinde uçtan uca doğrulama, AMP ve hız testi."""
    import io
    import time

    torch.manual_seed(42)
    model = sahne_hibrit_olustur(num_classes=2, dropout=0.25)
    ozet = sahne_model_ozeti(model)

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    pth_mb = len(buf.getvalue()) / (1024 ** 2)

    print("=== SAHNE HİBRİT MODEL ÖZETİ ===")
    for k, v in ozet.items():
        print(f"  {k}: {v}")
    print(f"  state_dict_pth_mb: {pth_mb:.4f} MB")

    assert ozet["parametre_f32_mb"] < 5.0, f"Model 5 MB sınırını aştı: {ozet['parametre_f32_mb']} MB"
    assert pth_mb < 5.0, f"state_dict boyutu 5 MB sınırını aştı: {pth_mb:.4f} MB"
    assert not model.srm_rgb_dal.srm.srm_cekirdek.requires_grad, "SRM çekirdekleri sabit (buffer) olmalı!"

    # Yardımcı fonksiyonlar (ELA, FFT, sinyal_tensoru_hazirla) testi
    rng = np.random.default_rng(42)
    ornek_bgr = rng.integers(0, 256, size=(320, 480, 3), dtype=np.uint8)
    ela_np = ela_haritasi_hesapla(ornek_bgr, kalite=90)
    fft_np = fft_haritasi_hesapla(ornek_bgr)
    assert ela_np.shape == (224, 224) and ela_np.dtype == np.float32
    assert float(ela_np.min()) >= 0.0 and float(ela_np.max()) <= 1.0
    assert fft_np.shape == (224, 224) and fft_np.dtype == np.float32 and np.isfinite(fft_np).all()

    t_rgb, t_ela, t_fft = sinyal_tensoru_hazirla(ornek_bgr, kalite=90, batch_ekle=True)
    assert t_rgb.shape == (1, 3, 224, 224)
    assert t_ela.shape == (1, 1, 224, 224)
    assert t_fft.shape == (1, 1, 224, 224)
    print(
        f"  Yardımcı fonksiyonlar: BAŞARILI | ELA=[{ela_np.min():.3f}, {ela_np.max():.3f}] | "
        f"FFT=[{fft_np.min():.3f}, {fft_np.max():.3f}]"
    )

    cihazlar = [torch.device("cpu")]
    if torch.cuda.is_available():
        cihazlar.append(torch.device("cuda"))

    for cihaz in cihazlar:
        cihaz_adi = (
            torch.cuda.get_device_name(0) if cihaz.type == "cuda" else "CPU"
        )
        print(f"\n=== BİRİM TESTİ: {cihaz.type.upper()} ({cihaz_adi}) ===")
        m = sahne_hibrit_olustur(num_classes=2, dropout=0.25).to(cihaz)
        m.train()

        x = torch.randn(2, 3, 224, 224, device=cihaz, requires_grad=True)
        y = torch.tensor([0, 1], dtype=torch.long, device=cihaz)

        # 1. Otomatik FFT + Fallback ELA + return_gates=True + Backward
        logits, gates = m(x, return_gates=True)
        assert logits.shape == (2, 2), f"Beklenen logits (2, 2), gelen {logits.shape}"
        assert gates.shape == (2, 2), f"Beklenen gates (2, 2), gelen {gates.shape}"
        assert torch.allclose(gates.sum(dim=-1), torch.ones(2, device=cihaz), atol=1e-5)
        assert m.son_kapi_agirliklari is not None and m.son_kapi_agirliklari.shape == (2, 2)

        loss = F.cross_entropy(logits, y)
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all(), "x.grad sonlu değil!"
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bozuk gradyan: {name}"

        # 2. Gerçek Q=90 ELA + önceden hesaplanmış FFT testi
        m.zero_grad(set_to_none=True)
        x_rgb_b = t_rgb.repeat(2, 1, 1, 1).to(cihaz)
        x_ela_b = t_ela.repeat(2, 1, 1, 1).to(cihaz)
        x_fft_b = t_fft.repeat(2, 1, 1, 1).to(cihaz)
        logits2, gates2 = m(x_rgb_b, x_ela=x_ela_b, x_fft=x_fft_b, return_gates=True)
        assert logits2.shape == (2, 2) and torch.isfinite(logits2).all()
        assert torch.allclose(gates2.sum(dim=-1), torch.ones(2, device=cihaz), atol=1e-5)

        # 3. Sadece x_ela verilip x_fft'nin GPU'da otomatik hesaplanması + CUDA AMP testi
        if cihaz.type == "cuda":
            m.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler("cuda")
            with torch.amp.autocast("cuda"):
                amp_logits, amp_gates = m(x_rgb_b, x_ela=x_ela_b, return_gates=True)
                amp_loss = F.cross_entropy(amp_logits, y)
            scaler.scale(amp_loss).backward()
            assert torch.isfinite(amp_logits).all() and torch.isfinite(amp_gates).all()
            print(f"  CUDA AMP testi: BAŞARILI (loss={amp_loss.item():.4f})")

        # 4. Tek kare (B=1) sıcak gecikme ölçümü (ms/kare)
        m.eval()
        x1 = t_rgb.to(cihaz)
        e1 = t_ela.to(cihaz)
        tekrar = 50 if cihaz.type == "cuda" else 10
        isinma = 10 if cihaz.type == "cuda" else 3
        with torch.inference_mode():
            for _ in range(isinma):
                _ = m(x1, x_ela=e1)
            if cihaz.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(tekrar):
                _ = m(x1, x_ela=e1)
            if cihaz.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        ms_kare = (t1 - t0) * 1000.0 / tekrar
        kapi = m.kapi_ozeti()
        print(
            f"  Forward/Backward: BAŞARILI | logits={tuple(logits.shape)} | "
            f"gates={tuple(gates.shape)} | kapi={kapi} | hız={ms_kare:.2f} ms/kare"
        )

    print("\nTÜM SAHNE HİBRİT BİRİM TESTLERİ BAŞARIYLA TAMAMLANDI.")


if __name__ == "__main__":
    _birim_testi_calistir()
