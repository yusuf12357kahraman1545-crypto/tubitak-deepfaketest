"""
Özgün Çift Dallı Hibrit Deepfake Tespit Mimarisi v2 (CiftDalliHibritAgV2)

%100 sıfırdan saf PyTorch (nn.Module) ile tasarlanmıştır; herhangi bir hazır
ön-eğitimli omurga (MobileNet, ResNet, EfficientNet, torchvision.models vb.) kullanmaz.

Hibrit v1 -> v2 Bilimsel Yenilikleri (TÜBİTAK 2204-A):
1. Sabit SRM Yüksek Geçiren Gürültü Artığı + IBN (Instance-Batch Norm) Uzamsal Dal:
   - 3x5x5 SRM çekirdekleriyle (9 kanal gürültü kalıntısı) kimlik/arka plan yerine
     manipülasyon sınır ve doku artıklarına odaklanır.
   - Erken katmanlarda IBN (InstanceNorm + BatchNorm) kullanarak aydınlatma ve renk
     dağılımı farklarını (FF++ -> Celeb-DF v2 alan kayması / domain shift) bastırır.
   - Coordinate Attention (konum-duyarlı yatay/dikey dikkat) ile çene, göz çevresi ve
     ağız birleştirme sınırlarını konum kaybı olmadan yakalar.
2. Çok Ölçekli Frekans Dalı (2B FFT Parlaklık + Kroma Spektrumu + Radyal/Azimutal Profil):
   - Parlaklık (Luma) ve Kroma farkı 2B FFT log-genlik spektrumlarını, radyal frekans
     uzaklığı ve 8x8 JPEG blok yönelimini yakalayan cos(4*theta) harmonik haritasıyla işler.
   - Ek olarak 16 halkalı radyal + 8 dilimli azimutal spektral enerji profilini doğrudan
     MLP ile çıkararak CNN spektral temsiliyle birleştirir.
3. Çapraz Dikkatli Kapılı Füzyon (Cross-Gated Fusion) + Sıcaklık Kalibrasyonu (Temperature Scaling):
   - Uzamsal ve frekans dalları birbirini karşılıklı kanal kapılarıyla modüle eder, ardından
     örnek bazlı öğrenilebilir kapı ağırlıkları (gate_srm_rgb + gate_fft = 1.0) hesaplanır.
   - Doğrulama seti üzerinde post-hoc optimize edilen sıcaklık parametresi (T) state_dict
     içinde buffer olarak saklanır; aşırı özgüvenli yanlış alarmları ve ECE'yi düşürür.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
ETIKET: Dict[str, int] = {"real": 0, "fake": 1}
_HANN_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}


def _hann_pencere_getir(h: int, w: int, device: torch.device) -> torch.Tensor:
    anahtar = (str(device), h, w)
    p = _HANN_CACHE.get(anahtar)
    if p is None:
        # Grad-CAM / autograd backward sırasında inference-tensor hatası oluşmaması için normal tensör olarak üret
        with torch.inference_mode(False):
            with torch.no_grad():
                wy = torch.hann_window(h, periodic=False, device=device, dtype=torch.float32)
                wx = torch.hann_window(w, periodic=False, device=device, dtype=torch.float32)
                p = (wy.unsqueeze(1) * wx.unsqueeze(0)).view(1, 1, h, w).clone()
        _HANN_CACHE[anahtar] = p
    return p


def cok_kanalli_fft_tensor(
    x_rgb: torch.Tensor,
    denormalize: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    RGB tensöründen GPU üzerinde FP32 AMP-güvenli, diferansiyellenebilir 2 kanallı
    2B FFT log-genlik spektrumu üretir:
      - Kanal 0: Parlaklık (Luma) 2B FFT log-genlik spektrumu (z-normalize)
      - Kanal 1: Kroma karşıtlığı (R - G + B - G) 2B FFT log-genlik spektrumu (z-normalize)
                 (Renk aktarımı ve GAN/difüzyon kroma izlerini yakalar.)

    Dönüş: `(B, 2, H, W)` (girdi 3B ise `(2, H, W)`) float32 tensör.
    """
    tek_ornek = x_rgb.ndim == 3
    if tek_ornek:
        x = x_rgb.unsqueeze(0)
    elif x_rgb.ndim == 4:
        x = x_rgb
    else:
        raise ValueError(f"x_rgb (B, 3, H, W) veya (3, H, W) olmalıdır; gelen: {tuple(x_rgb.shape)}")

    device_type = x.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x_f32 = x.float()
        if denormalize:
            mean = x_f32.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            std = x_f32.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
            x_img = x_f32 * std + mean
        else:
            x_img = x_f32

        luma = 0.299 * x_img[:, 0:1] + 0.587 * x_img[:, 1:2] + 0.114 * x_img[:, 2:3]
        chroma = 0.5 * (x_img[:, 0:1] - x_img[:, 1:2]) + 0.5 * (x_img[:, 2:3] - x_img[:, 1:2])

        ikili = torch.cat([luma, chroma], dim=1)  # (B, 2, H, W)
        ikili = ikili - ikili.mean(dim=(-2, -1), keepdim=True)

        # Önbellekli Hanning penceresi ile kenar sızıntısını azalt (sıfır ek bellek ayırma)
        h, w = ikili.shape[-2], ikili.shape[-1]
        ikili_p = ikili * _hann_pencere_getir(h, w, ikili.device)

        fft_c = torch.fft.fft2(ikili_p, norm="ortho")
        fft_s = torch.fft.fftshift(fft_c, dim=(-2, -1))
        mag = torch.sqrt(fft_s.real.pow(2) + fft_s.imag.pow(2) + 1e-8)
        log_spec = torch.log1p(mag)

        s_mean = log_spec.mean(dim=(-2, -1), keepdim=True)
        s_std = log_spec.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(eps)
        spec_norm = (log_spec - s_mean) / s_std

    return spec_norm.squeeze(0) if tek_ornek else spec_norm


class SabitSRMKatmani(nn.Module):
    """
    Sabit (eğitilmeyen) 3 adet 5x5 SRM (Steganalysis Rich Model) yüksek geçiren
    filtreyi her RGB kanalına ayrı uygulayarak 9 kanallı gürültü artığı üretir.
    """

    def __init__(self, clamp_degeri: float = 3.0) -> None:
        super().__init__()
        self.clamp_degeri = clamp_degeri

        # 1) 2. derece yatay/dikey keskin kenar artığı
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

        # 2) 3x3 SQUARE izotropik yüksek geçiren artık
        k2 = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, -1, -1, -1, 0],
                [0, -1, 8, -1, 0],
                [0, -1, -1, -1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ) / 8.0

        # 3) 5x5 geniş komşuluk doku/birleştirme artığı
        k3 = np.array(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ],
            dtype=np.float32,
        ) / 12.0

        baz = np.stack([k1, k2, k3], axis=0)  # (3, 5, 5)
        agirlik = np.zeros((9, 1, 5, 5), dtype=np.float32)
        for c in range(3):
            agirlik[c * 3 : (c + 1) * 3, 0] = baz

        self.register_buffer("srm_weight", torch.from_numpy(agirlik))
        self.register_buffer("im_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        # [0, 1] bandına geri getirip yüksek geçiren gürültü artığını çıkar
        x_01 = x_rgb * self.im_std.to(dtype=x_rgb.dtype) + self.im_mean.to(dtype=x_rgb.dtype)
        artik = F.conv2d(x_01, self.srm_weight.to(dtype=x_rgb.dtype), padding=2, groups=3)
        return torch.clamp(artik * 4.0, -self.clamp_degeri, self.clamp_degeri)


class IBN2d(nn.Module):
    """
    Instance-Batch Normalization (IBN): Kanalların yarısına aydınlatma/renk-tonu
    değişmezliği sağlayan InstanceNorm2d, diğer yarısına BatchNorm2d uygular.
    """

    def __init__(self, kanallar: int) -> None:
        super().__init__()
        self.yari = kanallar // 2
        self.in_norm = nn.InstanceNorm2d(self.yari, affine=True, eps=1e-5)
        self.bn_norm = nn.BatchNorm2d(kanallar - self.yari)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.yari, x.size(1) - self.yari], dim=1)
        return torch.cat([self.in_norm(x1), self.bn_norm(x2)], dim=1)


class CoordinateAttention(nn.Module):
    """
    Coordinate Attention (Konum-Duyarlı Kanal & Uzam Dikkati):
    Yatay (H, 1) ve dikey (1, W) yönde ayrı havuzlama yaparak yüz birleştirme
    sınırlarının (çene hattı, göz, burun, ağız maskesi) tam koordinat bilgisini korur.
    """

    def __init__(self, kanallar: int, indirgeme: int = 4, min_gizli: int = 12) -> None:
        super().__init__()
        gizli = max(kanallar // indirgeme, min_gizli)
        self.conv1 = nn.Conv2d(kanallar, gizli, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(gizli)
        self.akt = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(gizli, kanallar, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(gizli, kanallar, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)

        birlesik = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        birlesik = self.akt(self.bn1(self.conv1(birlesik)))
        s_h, s_w = torch.split(birlesik, [h, w], dim=2)
        s_w = s_w.permute(0, 1, 3, 2)  # (B, hidden, 1, W)

        a_h = torch.sigmoid(self.conv_h(s_h))
        a_w = torch.sigmoid(self.conv_w(s_w))
        return x * a_h * a_w


class DSConvCoordBlok(nn.Module):
    """Depthwise Separable Conv + (IBN veya BN) + SiLU + CoordinateAttention + Residual."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_ibn: bool = False,
        use_ca: bool = True,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=pad, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
        )
        norm_katmani = IBN2d(out_ch) if use_ibn else nn.BatchNorm2d(out_ch)
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            norm_katmani,
            nn.SiLU(inplace=True),
        )
        self.ca = CoordinateAttention(out_ch) if use_ca else nn.Identity()
        self.drop_path = drop_path

        if stride == 1 and in_ch == out_ch:
            self.skip: nn.Module = nn.Identity()
        else:
            katmanlar: List[nn.Module] = []
            if stride > 1:
                katmanlar.append(nn.AvgPool2d(kernel_size=stride, stride=stride))
            katmanlar.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ])
            self.skip = nn.Sequential(*katmanlar)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ca(self.pw(self.dw(x)))
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.size(0), 1, 1, 1), dtype=out.dtype, device=out.device).bernoulli_(keep)
            out = out / keep * mask
        return out + self.skip(x)


class SRMRGBUzamsalDaliV2(nn.Module):
    """
    SRM Gürültü Artığı (9 kanal) + RGB (3 kanal) = 12 kanallı girişi IBN ve
    Coordinate Attention bloklarıyla işleyen alan-genellemeli uzamsal dal.
    """

    def __init__(self, embed_dim: int = 176) -> None:
        super().__init__()
        self.srm = SabitSRMKatmani()
        self.stem = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=3, stride=2, padding=1, bias=False),
            IBN2d(32),
            nn.SiLU(inplace=True),
            DSConvCoordBlok(32, 32, kernel_size=3, stride=1, use_ibn=True, use_ca=False),
        )
        # 112 -> 56 (IBN aktif: alan kaymasına karşı stil/ışık normalizasyonu)
        self.asama1 = nn.Sequential(
            DSConvCoordBlok(32, 56, kernel_size=3, stride=2, use_ibn=True, use_ca=False, drop_path=0.02),
            DSConvCoordBlok(56, 56, kernel_size=3, stride=1, use_ibn=True, use_ca=True, drop_path=0.03),
        )
        # 56 -> 28
        self.asama2 = nn.Sequential(
            DSConvCoordBlok(56, 96, kernel_size=5, stride=2, use_ibn=True, use_ca=False, drop_path=0.05),
            DSConvCoordBlok(96, 96, kernel_size=3, stride=1, use_ibn=False, use_ca=True, drop_path=0.06),
        )
        # 28 -> 14
        self.asama3 = nn.Sequential(
            DSConvCoordBlok(96, 144, kernel_size=5, stride=2, use_ibn=False, use_ca=False, drop_path=0.08),
            DSConvCoordBlok(144, 144, kernel_size=3, stride=1, use_ibn=False, use_ca=True, drop_path=0.08),
        )
        # 14 -> 7 (Grad-CAM hedef katmanı: asama4[-1])
        self.asama4 = nn.Sequential(
            DSConvCoordBlok(144, embed_dim, kernel_size=3, stride=2, use_ibn=False, use_ca=False, drop_path=0.10),
            DSConvCoordBlok(embed_dim, embed_dim, kernel_size=3, stride=1, use_ibn=False, use_ca=True, drop_path=0.10),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.kafa_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def ozellik_haritasi(self, x_rgb: torch.Tensor) -> torch.Tensor:
        srm_artik = self.srm(x_rgb)
        girdi = torch.cat([x_rgb, srm_artik], dim=1)  # (B, 12, H, W)
        x = self.stem(girdi)
        x = self.asama1(x)
        x = self.asama2(x)
        x = self.asama3(x)
        x = self.asama4(x)
        return x

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        fmap = self.ozellik_haritasi(x_rgb)
        avg_f = self.avg_pool(fmap).flatten(1)
        max_f = self.max_pool(fmap).flatten(1)
        return self.kafa_proj(torch.cat([avg_f, max_f], dim=1))


class CokOlcekliFrekansDaliV2(nn.Module):
    """
    2 kanallı (Luma + Kroma) 2B FFT log-spektrumu + Radyal/Azimutal koordinat
    haritalarını hem 2B CNN hem de açık 16-halka radyal + 8-dilim azimutal
    spektral profil MLP'si ile işleyen çok ölçekli frekans dalı.
    """

    def __init__(
        self,
        embed_dim: int = 176,
        ref_boyut: int = 224,
        n_radyal: int = 16,
        n_azimut: int = 8,
    ) -> None:
        super().__init__()
        self.n_radyal = n_radyal
        self.n_azimut = n_azimut

        radyal, cos4t = self._koordinat_haritalari(ref_boyut, ref_boyut)
        halka_maske, dilim_maske = self._profil_maskeleri(56, 56, n_radyal, n_azimut)
        birlesik_maske = torch.cat([halka_maske, dilim_maske], dim=0).flatten(1).t().contiguous()  # (3136, R+A)
        self.register_buffer("radyal_harita", radyal, persistent=False)
        self.register_buffer("azimut_cos4_harita", cos4t, persistent=False)
        self.register_buffer("profil_proj_mat", birlesik_maske, persistent=False)

        # 2 (Luma+Kroma FFT) + 1 (radyal) + 1 (cos4theta) = 4 kanal
        cnn_dim = embed_dim - 48
        self.stem = nn.Sequential(
            nn.Conv2d(4, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blok1 = DSConvCoordBlok(24, 40, kernel_size=3, stride=2, use_ca=False)
        self.blok2 = DSConvCoordBlok(40, 72, kernel_size=5, stride=2, use_ca=True)
        self.blok3 = DSConvCoordBlok(72, 112, kernel_size=5, stride=2, use_ca=False)
        self.blok4 = DSConvCoordBlok(112, cnn_dim, kernel_size=3, stride=2, use_ca=True)
        self.gap = nn.AdaptiveAvgPool2d(1)

        profil_girdi_dim = 2 * (n_radyal + n_azimut)  # Luma + Kroma için radyal + azimutal enerji
        self.profil_mlp = nn.Sequential(
            nn.Linear(profil_girdi_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.SiLU(inplace=True),
        )
        self.birlesim = nn.Sequential(
            nn.Linear(cnn_dim + 48, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _koordinat_haritalari(h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        yy = torch.linspace(-1.0, 1.0, steps=h)
        xx = torch.linspace(-1.0, 1.0, steps=w)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r = torch.sqrt(gx.pow(2) + gy.pow(2)) / math.sqrt(2.0)
        theta = torch.atan2(gy, gx)
        cos4t = torch.cos(4.0 * theta)
        return r.view(1, 1, h, w), cos4t.view(1, 1, h, w)

    @staticmethod
    def _profil_maskeleri(
        h: int, w: int, n_radyal: int, n_azimut: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        yy = torch.linspace(-1.0, 1.0, steps=h)
        xx = torch.linspace(-1.0, 1.0, steps=w)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        r = torch.sqrt(gx.pow(2) + gy.pow(2)) / math.sqrt(2.0)
        theta = torch.atan2(gy, gx)

        sinirlar = torch.linspace(0.0, 1.0, steps=n_radyal + 1)
        halkalar = []
        for i in range(n_radyal):
            m = ((r >= sinirlar[i]) & (r < sinirlar[i + 1])).float()
            halkalar.append(m / m.sum().clamp_min(1.0))
        halka_maske = torch.stack(halkalar, dim=0)

        aci_sinirlar = torch.linspace(-math.pi, math.pi, steps=n_azimut + 1)
        dilimler = []
        yf_bolge = (r >= 0.15) & (r <= 0.95)
        for j in range(n_azimut):
            m = (yf_bolge & (theta >= aci_sinirlar[j]) & (theta < aci_sinirlar[j + 1])).float()
            dilimler.append(m / m.sum().clamp_min(1.0))
        dilim_maske = torch.stack(dilimler, dim=0)
        return halka_maske, dilim_maske

    def _spektral_profil(self, x_fft2: torch.Tensor) -> torch.Tensor:
        x_p = F.adaptive_avg_pool2d(x_fft2, (56, 56)).flatten(2)  # (B, 2, 3136)
        mat = self.profil_proj_mat.to(dtype=x_p.dtype)  # (3136, R+A)
        prof = torch.matmul(x_p, mat).flatten(1)  # (B, 2*(R+A))
        return self.profil_mlp(prof)

    def forward(self, x_fft2: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_fft2.shape
        if c == 1:
            x_fft2 = x_fft2.repeat(1, 2, 1, 1)

        radyal = self.radyal_harita
        cos4t = self.azimut_cos4_harita
        if radyal.shape[-2:] != (h, w):
            radyal = F.interpolate(radyal, size=(h, w), mode="bilinear", align_corners=False)
            cos4t = F.interpolate(cos4t, size=(h, w), mode="bilinear", align_corners=False)
        radyal = radyal.to(dtype=x_fft2.dtype).expand(b, -1, -1, -1)
        cos4t = cos4t.to(dtype=x_fft2.dtype).expand(b, -1, -1, -1)

        girdi = torch.cat([x_fft2, radyal, cos4t], dim=1)
        f_cnn = self.gap(self.blok4(self.blok3(self.blok2(self.blok1(self.stem(girdi)))))).flatten(1)
        f_prof = self._spektral_profil(x_fft2)
        return self.birlesim(torch.cat([f_cnn, f_prof], dim=1))


class CaprazKapiliFuzyonV2(nn.Module):
    """
    Çapraz Dikkatli Kapılı Füzyon (Cross-Gated Fusion):
    1) Frekans dalı uzamsal dalın kanallarını modüle eder (ağır sıkıştırmada gürültü kanallarını bastırır).
    2) Uzamsal dal frekans dalının kanallarını modüle eder.
    3) Örnek bazlı yumuşak modalite kapıları (gate_srm_rgb, gate_fft; toplam = 1.0) üretilir.
    """

    def __init__(self, embed_dim: int = 176, dropout: float = 0.30) -> None:
        super().__init__()
        self.norm_srm = nn.LayerNorm(embed_dim)
        self.norm_fft = nn.LayerNorm(embed_dim)

        gizli = max(embed_dim // 2, 64)
        self.fft_to_srm_gate = nn.Sequential(
            nn.Linear(embed_dim, gizli),
            nn.SiLU(inplace=True),
            nn.Linear(gizli, embed_dim),
            nn.Sigmoid(),
        )
        self.srm_to_fft_gate = nn.Sequential(
            nn.Linear(embed_dim, gizli),
            nn.SiLU(inplace=True),
            nn.Linear(gizli, embed_dim),
            nn.Sigmoid(),
        )

        self.modalite_kapi = nn.Sequential(
            nn.Linear(embed_dim * 2, gizli),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(gizli, 2),
        )
        nn.init.zeros_(self.modalite_kapi[-1].weight)
        nn.init.zeros_(self.modalite_kapi[-1].bias)

        self.fuzyon_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim, bias=False),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(
        self, f_srm: torch.Tensor, f_fft: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.norm_srm(f_srm)
        f = self.norm_fft(f_fft)

        # Çapraz kanal modülasyonu (artık bağlantılı)
        s_cross = s * (0.5 + self.fft_to_srm_gate(f))
        f_cross = f * (0.5 + self.srm_to_fft_gate(s))

        birlesik = torch.cat([s_cross, f_cross], dim=1)
        gates = F.softmax(self.modalite_kapi(birlesik), dim=-1)  # (B, 2)

        g_srm = gates[:, 0:1]
        g_fft = gates[:, 1:2]
        kapili = torch.cat([g_srm * s_cross, g_fft * f_cross], dim=1)
        f_out = self.fuzyon_proj(kapili) + (g_srm * s_cross + g_fft * f_cross)
        return f_out, gates


class CiftDalliHibritAgV2(nn.Module):
    """
    Çift Dallı Hibrit Deepfake Tespit Ağı v2:
      - SRM + RGB + IBN + CoordinateAttention Uzamsal Dal
      - Luma/Kroma 2B FFT + Radyal/Azimutal Spektral Profil Frekans Dalı
      - Çapraz Dikkatli Kapılı Füzyon
      - Post-hoc Sıcaklık Kalibrasyonu (`sicaklik` buffer'ı state_dict içinde taşınır)
      - Ablasyon modları (`mod="tam" | "sadece_rgb" | "sadece_fft"`)
    """

    def __init__(
        self,
        num_classes: int = 2,
        dropout: float = 0.30,
        embed_dim: int = 176,
        mod: str = "tam",
    ) -> None:
        super().__init__()
        if mod not in ("tam", "sadece_rgb", "sadece_fft"):
            raise ValueError(f"Geçersiz mod: {mod}")
        self.num_classes = num_classes
        self.dropout = dropout
        self.embed_dim = embed_dim
        self.mod = mod

        self.rgb_dal = SRMRGBUzamsalDaliV2(embed_dim=embed_dim)
        self.fft_dal = CokOlcekliFrekansDaliV2(embed_dim=embed_dim)
        self.fuzyon = CaprazKapiliFuzyonV2(embed_dim=embed_dim, dropout=dropout)
        self.siniflandirici = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes),
        )

        # Post-hoc sıcaklık kalibrasyon parametresi (eğitimde 1.0 sabit, sonra val üzerinde fit edilir)
        self.register_buffer("sicaklik", torch.ones(1, dtype=torch.float32))
        self.son_kapi_agirliklari: Optional[torch.Tensor] = None

        self._agirliklari_baslat()

    @property
    def gradcam_hedef_katman(self) -> nn.Module:
        """Grad-CAM çıkarımı için (B, C, 7, 7) boyutlu son uzamsal evrişim bloğu."""
        return self.rgb_dal.asama4[-1]

    def _agirliklari_baslat(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.LayerNorm)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.zeros_(self.fuzyon.modalite_kapi[-1].weight)
        nn.init.zeros_(self.fuzyon.modalite_kapi[-1].bias)

    def sicaklik_ayarla(self, yeni_t: float) -> None:
        self.sicaklik.fill_(max(0.05, float(yeni_t)))

    def kapi_ozeti(self) -> Optional[Dict[str, float]]:
        if self.son_kapi_agirliklari is None:
            return None
        return {
            "gate_srm_rgb": float(self.son_kapi_agirliklari[:, 0].mean().item()),
            "gate_fft": float(self.son_kapi_agirliklari[:, 1].mean().item()),
            "temperature": float(self.sicaklik.item()),
        }

    def forward(
        self,
        x_rgb: torch.Tensor,
        x_fft: Optional[torch.Tensor] = None,
        return_gates: bool = False,
        kalibre_uygula: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        b = x_rgb.size(0)
        if self.mod == "sadece_rgb":
            f_fused = self.rgb_dal(x_rgb)
            gates = x_rgb.new_tensor([1.0, 0.0]).unsqueeze(0).expand(b, -1)
        elif self.mod == "sadece_fft":
            if x_fft is None:
                x_fft = cok_kanalli_fft_tensor(x_rgb, denormalize=True)
            f_fused = self.fft_dal(x_fft.to(device=x_rgb.device, dtype=x_rgb.dtype))
            gates = x_rgb.new_tensor([0.0, 1.0]).unsqueeze(0).expand(b, -1)
        else:
            if x_fft is None:
                x_fft = cok_kanalli_fft_tensor(x_rgb, denormalize=True)
            f_srm = self.rgb_dal(x_rgb)
            f_fft = self.fft_dal(x_fft.to(device=x_rgb.device, dtype=f_srm.dtype))
            f_fused, gates = self.fuzyon(f_srm, f_fft)

        self.son_kapi_agirliklari = gates.detach()
        logits = self.siniflandirici(f_fused)

        if kalibre_uygula and not self.training:
            t_val = self.sicaklik.to(device=logits.device, dtype=logits.dtype).clamp_min(0.05)
            logits = logits / t_val

        if return_gates:
            return logits, gates
        return logits


def hibrit_v2_olustur(
    num_classes: int = 2,
    dropout: float = 0.30,
    embed_dim: int = 176,
    mod: str = "tam",
) -> CiftDalliHibritAgV2:
    """CiftDalliHibritAgV2 fabrika fonksiyonu."""
    return CiftDalliHibritAgV2(
        num_classes=num_classes, dropout=dropout, embed_dim=embed_dim, mod=mod
    )


def model_v2_ozet_bilgisi(model: nn.Module) -> Dict[str, object]:
    toplam_param = sum(p.numel() for p in model.parameters())
    egitilebilir_param = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bayt = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bayt = sum(b.numel() * b.element_size() for b in model.buffers())
    toplam_mb = (param_bayt + buffer_bayt) / (1024 ** 2)
    dal_param = {}
    for ad in ("rgb_dal", "fft_dal", "fuzyon", "siniflandirici"):
        alt = getattr(model, ad, None)
        if isinstance(alt, nn.Module):
            dal_param[ad] = sum(p.numel() for p in alt.parameters())
    return {
        "model_adi": model.__class__.__name__,
        "toplam_parametre": toplam_param,
        "egitilebilir_parametre": egitilebilir_param,
        "parametre_f32_mb": round((toplam_param * 4) / (1024 ** 2), 4),
        "toplam_mb": round(toplam_mb, 4),
        "sicaklik_T": round(float(getattr(model, "sicaklik", torch.ones(1)).item()), 4),
        "dal_parametreleri": dal_param,
    }


def ece_hesapla(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """İkili sınıflandırma için Expected Calibration Error (ECE) hesaplar."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    tahmin = (p >= 0.5).astype(np.int64)
    guven = np.where(tahmin == 1, p, 1.0 - p)
    dogru = (tahmin == y).astype(np.float64)

    sinirlar = np.linspace(0.5, 1.0, n_bins + 1)
    n = max(len(y), 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (guven >= sinirlar[i]) & (guven <= sinirlar[i + 1])
        else:
            mask = (guven >= sinirlar[i]) & (guven < sinirlar[i + 1])
        adet = int(mask.sum())
        if adet > 0:
            ort_guven = float(guven[mask].mean())
            ort_dogru = float(dogru[mask].mean())
            ece += (adet / n) * abs(ort_dogru - ort_guven)
    return float(ece)


def hibrit_v2_gradcam(
    model: CiftDalliHibritAgV2,
    yuz_bgr: np.ndarray,
    hedef: int = 1,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, float]]:
    """
    CiftDalliHibritAgV2 üzerinde Grad-CAM ısı haritası üretir.
    Dönüş: (bindirilmis_rgb_224, ham_cam_224, sahte_olasilik, kapi_ozeti_dict)
    """
    was_training = model.training
    model.eval()
    cihaz = next(model.parameters()).device

    if yuz_bgr.shape[:2] != (224, 224):
        yuz_224 = cv2.resize(yuz_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    else:
        yuz_224 = yuz_bgr

    rgb = cv2.cvtColor(yuz_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_np = np.array(IMAGENET_MEAN, dtype=np.float32)
    std_np = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (rgb - mean_np) / std_np
    x = torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1))).unsqueeze(0).to(cihaz)

    aktivasyonlar: List[torch.Tensor] = []
    gradyanlar: List[torch.Tensor] = []

    def ileri_kanca(_m: nn.Module, _inp: object, out: torch.Tensor) -> None:
        aktivasyonlar.append(out)
        out.register_hook(lambda g: gradyanlar.append(g))

    h = model.gradcam_hedef_katman.register_forward_hook(ileri_kanca)
    try:
        with torch.enable_grad():
            x.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits, gates = model(x, return_gates=True, kalibre_uygula=True)
            olasilik = float(torch.softmax(logits, dim=1)[0, 1].detach().item())
            logits[0, hedef].backward()
    finally:
        h.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    act = aktivasyonlar[0].detach()[0]
    grad = gradyanlar[0].detach()[0]
    cam = torch.relu((grad.mean(dim=(1, 2), keepdim=True) * act).sum(dim=0)).cpu().numpy()
    ham_max = float(cam.max())
    cam_224 = cv2.resize(cam, (224, 224))
    cam_norm = (cam_224 - cam_224.min()) / (cam_224.max() - cam_224.min() + 1e-8)

    isi_bgr = cv2.applyColorMap(np.uint8(255.0 * cam_norm), cv2.COLORMAP_JET)
    birlesik_bgr = cv2.addWeighted(yuz_224, 0.55, isi_bgr, 0.45, 0)
    birlesik_rgb = cv2.cvtColor(birlesik_bgr, cv2.COLOR_BGR2RGB)

    kapi_bilgi = {
        "gate_srm_rgb": float(gates[0, 0].detach().item()),
        "gate_fft": float(gates[0, 1].detach().item()),
        "ham_max": ham_max,
        "temperature": float(model.sicaklik.item()),
    }
    return birlesik_rgb, cam_norm.astype(np.float32), olasilik, kapi_bilgi


def _birim_testi() -> None:
    import io
    import time

    torch.manual_seed(42)
    m_cpu = hibrit_v2_olustur()
    ozet = model_v2_ozet_bilgisi(m_cpu)
    buf = io.BytesIO()
    torch.save(m_cpu.state_dict(), buf)
    pth_mb = len(buf.getvalue()) / (1024 ** 2)

    print("=== HİBRİT V2 MODEL ÖZETİ ===")
    for k, v in ozet.items():
        print(f"  {k}: {v}")
    print(f"  state_dict_pth_mb: {pth_mb:.4f} MB")

    assert pth_mb < 5.0, f"Boyut 5.0 MB sınırını aştı: {pth_mb:.4f} MB"

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = hibrit_v2_olustur().to(cihaz)
    m.train()
    x = torch.randn(2, 3, 224, 224, device=cihaz, requires_grad=True)
    y = torch.tensor([0, 1], device=cihaz)

    logits, gates = m(x, return_gates=True)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    assert logits.shape == (2, 2) and gates.shape == (2, 2)
    assert torch.isfinite(x.grad).all()

    # Sıcaklık kalibrasyonu testi
    m.eval()
    m.sicaklik_ayarla(1.65)
    with torch.inference_mode():
        l_cal = m(x, kalibre_uygula=True)
        l_ham = m(x, kalibre_uygula=False)
    assert torch.allclose(l_cal * 1.65, l_ham, atol=1e-4)

    # Grad-CAM testi
    sahte_yuz = np.random.randint(30, 220, (224, 224, 3), dtype=np.uint8)
    ov_rgb, cam_224, p_fake, kapi = hibrit_v2_gradcam(m, sahte_yuz, hedef=1)
    assert ov_rgb.shape == (224, 224, 3) and cam_224.shape == (224, 224)
    print(f"  Grad-CAM OK | p_fake={p_fake:.4f} | kapi={kapi}")

    # GPU / CPU gecikme testi (< 20 ms hedefi)
    x1 = torch.randn(1, 3, 224, 224, device=cihaz)
    with torch.inference_mode():
        for _ in range(20):
            _ = m(x1)
        if cihaz.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        tekrar = 80 if cihaz.type == "cuda" else 15
        for _ in range(tekrar):
            _ = m(x1)
        if cihaz.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / tekrar
    print(f"  Cihaz={cihaz} | Tek kare gecikme={ms:.2f} ms/kare (< 20 ms hedefi)")
    if cihaz.type == "cuda":
        assert ms < 20.0, f"GPU gecikmesi 20 ms sınırını aştı: {ms:.2f} ms"
    print("TÜM HİBRİT V2 BİRİM TESTLERİ BAŞARILI!")


if __name__ == "__main__":
    _birim_testi()
