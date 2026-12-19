# TÜBİTAK 2204-A Deepfake XAI — Anatomi ve Arayüz Hata Analizi & İyileştirme Raporu

**Tarih:** 19.12.2026  
**Proje Klasörü:** `C:\streamlit_yayin` (`tubitak-deepfaketest`)  
**Etkilenen Dosyalar:** `anatomi_ve_sahne.py`, `app.py`

---

## 1. Ana Problem: Anatomi Katmanının Portre / Üst Gövde AI Fotoğraflarında Hatalı Pasif Kalması

### Kök Nedenler
1. **Aşırı Katı MediaPipe Güven Eşiği (`0.75`):** `anatomi_ve_sahne.py` içindeki `mediapipe_modelleri_yukle()` fonksiyonunda `min_pose_detection_confidence=0.75` ve `min_pose_presence_confidence=0.75` kullanıldığı için aşırı orantısız üst gövde/portre AI fotoğraflarında (`test_foto_2.jpg`) MediaPipe hiçbir poz noktası döndürmüyordu.
2. **Kalça Eklemi Zorunluluğu (`temel_eklemler = (11, 12, 13, 14, 23, 24)`):** Sistem yalnızca tam vücut karelerinde (kalçalar görünürken) aktifleşiyordu. Yakın çekim/selfie/portre fotoğraflarında kalçalar kadraj dışında (`y > 1.0`) kaldığı için omuz, baş ve üst gövde açıkça görünmesine rağmen katman `%0,0 / Tespit Yok (Pasif)` veriyordu.
3. **Kare-İçi (`in-frame`) Koordinat Doğrulaması Eksikliği:** MediaPipe'ın kadraj dışına tahmin ettiği (`x < 0`, `x > 1`, `y > 1`) veya göğüs üzerine halüsinasyonla yerleştirdiği eklemler filtrelenmiyordu.
4. **Üst Gövde / Göğüs–Baş Oranı ve Doku Analizi Eksikliği:** Sadece omuz/kalça ve kol uzunluğu kontrol ediliyor; üst gövde oranları (omuz/baş, baş–omuz dikey oranı, üst gövde/yüz alan oranı ve yüz–gövde doku/parlaklık tutarlılığı) hiç ölçülmüyordu.

### Uygulanan Bilimsel Çözüm (`anatomi_ve_sahne.py`)
- Poz güven eşiği `0.75` → `0.50`, el güven eşiği `0.75` → `0.60` olarak güncellendi; her eklem için hem görünürlük (`visibility >= 0.65`) hem de **kare-içi koordinat kontrolü** (`0.02 <= x, y <= 0.98`, `_eklem_karede_mi`) eklendi.
- **Çift Modlu Poz Analizi** eklendi:
  - **Tam Gövde Modu:** Omuz + dirsek + kalça kadraj içi görünürse tüm gövde ve uzuv simetrisi + üst gövde analizi çalışır.
  - **Üst Gövde / Portre Modu (`_ust_govde_oran_ve_doku_analiz`):** Burun, kulaklar ve her iki omuz kadraj içinde görünür ve omuz altında yeterli gövde alanı (`>= %20` yükseklik) varsa devreye girer:
    1. **Omuz/Baş Genişlik Oranı** (doğal aralık: `1.60 – 3.05`)
    2. **Baş–Omuz Dikey Oranı** (doğal aralık: `0.72 – 1.22`)
    3. **Üst Gövde / Yüz Cilt Alan Oranı** (`YCrCb ∩ HSV ∩ düşük yerel varyans` maskesiyle desenli kıyafetleri dışlayarak üst gövde cilt alanını ve baskın sürekli konturu yüz alanıyla karşılaştırır)
    4. **Yüz–Üst Gövde Doku ve Parlaklık Tutarlılığı** (Laplacian mikro-doku oranı + sentetik parlaklık/specular oranı)
- **Yanlış Pozitif Koruması:** 224×224 yüz kırpımı olan hazır örnekler (`ornek_1_c23_fake.png`, `ornek_2_ai_q95_fake.png`, `ornek_3_c23_real.png`) omuzları kadraj dışında kaldığı için `has_anatomy=False` (%0.0 Pasif) kalmaya devam etti.

### Öncesi / Sonrası Karşılaştırmalı Test Sonuçları

| Test Görseli | Öncesi — Anatomi Durumu | Öncesi — Anatomi Skoru | Sonrası — Anatomi Durumu | Sonrası — Anatomi Skoru | Birleşik Risk (Önce → Sonra) | Nihai Karar (Sonrası) |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `test_foto_1.jpg` (AI portre 1) | Tespit Yok (Pasif) | `%0.0` | `Pose: Üst Gövde \| 4 oran` | **`%67.9`** | `%8.9` → **`%52.0`** | **Kısmi / Bölgesel Anatomik Manipülasyon** |
| `test_foto_2.jpg` (AI portre 2 — büyütülmüş göğüs) | Tespit Yok (Pasif) | `%0.0` | `Pose: Üst Gövde \| 4 oran` | **`%81.7`** | `%7.6` → **`%61.7`** | **Kısmi / Bölgesel Anatomik Manipülasyon** |
| `ornek_1_c23_fake.png` (224×224 yüz) | Pasif | `%0.0` | Pasif (0 yanlış pozitif) | `%0.0` | Değişmedi | Değişmedi |
| `ornek_2_ai_q95_fake.png` (224×224 yüz) | Pasif | `%0.0` | Pasif (0 yanlış pozitif) | `%0.0` | Değişmedi | Değişmedi |
| `ornek_3_c23_real.png` (224×224 yüz) | Pasif | `%0.0` | Pasif (0 yanlış pozitif) | `%0.0` | Değişmedi | Değişmedi |

> **Rapor Notu (Adaptif Bölgesel Füzyon — Seyrelme Etkisi Çözümü):** Yüz ve arka planı gerçek bırakılıp yalnızca vücut bölgesinde yapay zekâ düzenlemesi (inpainting / oran büyütme) yapılan görüntülerde, sabit `%10` anatomi ağırlığı bölgesel anomaliyi seyrelterek yanlış biçimde "Doğal Kamera Kaydı" kararına yol açıyordu. Bu sorun için **Adaptif Bölgesel Füzyon** kuralı eklendi: Anatomik anomali `≥ %55` olduğunda birleşik skor `0.30 × Temel + 0.70 × Anatomi` ile güncellenerek sistem **"⚠️ KISMİ / BÖLGESEL ANATOMİK MANİPÜLASYON TESPİT EDİLDİ"** uyarısı vermektedir.

---

## 2. Tarayıcı Testinde Tespit Edilip Düzeltilen Diğer Arayüz ve Mantık Hataları (`app.py`)

1. **Ham `</div>` HTML Sızıntısı (`Birleşik Risk Göstergesi`):** `st.markdown(..., unsafe_allow_html=True)` bloğunda 20 boşluk girintili `</div>` satırı Markdown tarafından kod bloğu olarak yorumlanıp risk göstergesinin altında beyaz kutu içinde ham `</div>` olarak görünüyordu. **Düzeltildi** (satır içi tek blok HTML üretimine geçildi).
2. **Koyu Tema Buton ve Kontrast Hataları:**
   - Dosya yükleme (`Upload`) butonu ve `🗑️ Test Geçmişini Sıfırla` butonu beyaz zemin üzerinde beyaz yazı nedeniyle okunamıyordu. **Düzeltildi** (`#1e293b` koyu zemin + `#f8fafc` yazı).
   - `st.expander` başlığı fare üzerine gelince beyaz zemine dönüp metni kaybediyordu. **Düzeltildi**.
   - Bölüm B'deki `st.radio` seçenekleri, dosya yükleme açıklama yazısı (`200MB per file...`) ve `st.selectbox` etiketleri koyu lacivert zeminde koyu gri kalıyordu. **Düzeltildi**.
3. **Metrik Kartı (`stMetricDelta`) Taşma ve Kelime Bölünmesi:** 5 sütunlu özet kartlarında beyaz hap kutuların üst/alt yazıları kırpılıyor ve kelimeler ortadan bölünüyordu. **Düzeltildi** (koyu yarı saydam rozet + `word-break: normal`).
4. **Etiket Tekrarı ve Ondalık Tutarsızlığı:**
   - 2. kartta `2. Özgün SahneHibritAg (%22 (SahneHibritAg))` şeklinde çift parantez tekrarı vardı → `2. Özgün SahneHibritAg (%20 Ağırlık)` olarak sadeleştirildi.
   - 4. kartta `%0,0` (virgüllü) kullanılırken diğer tüm kartlarda `%0.0` (noktalı) kullanılıyordu ve delta ile alt başlık aynı metni tekrarlıyordu. **Standartlaştırıldı**.
5. **Yerel Akademik Sentez Metin Çelişkisi (`_yerel_uzman_yorumu`):** Görsel "Gerçek" olarak sınıflandırıldığında bile `"kararda 2. Katman (sıfırdan üretken AI yüz) sinyali belirleyici olmuştur"` ifadesi yazılıyordu. **Düzeltildi** (gerçek kararlarında tüm yüz katmanlarının düşük sahtecilik olasılığı ürettiği belirtildi; yüksek anatomi anomalisi `≥%50` olduğunda raporda açıkça vurgulanması sağlandı).

---

## 3. Yeni Nesil Difüzyon (OOD) ve Profil Baloncuğu İyileştirmeleri (`app.py`, 0 MB Ek RAM)

1. **Baskın Ana Yüz Filtresi (`yuzleri_tespit_et_ve_sure`):** Bir karede birden fazla yüz tespit edildiğinde, en büyük (ana) yüz alanının `%15`'inden küçük ikincil yüzler (sohbet/reklam ekran görüntüsündeki köşe profil baloncukları ve küçük avatarlar) analizden elenir (`filtered_small_faces`). Kalabalık sahnelerdeki eş ölçekli gerçek yüzler (`>= %15`) korunur.
2. **0-RAM Gemini Multimodal Görsel Adli İnceleme (`gemini_gorsel_adli_analiz`):** `GEMINI_API_KEY` tanımlı ortamlarda (ör. Streamlit Secrets), görselin en uzun kenarı 768 px'e küçültülmüş hafif JPEG kopyası yerel bellek harcamadan Gemini Multimodal API'ye gönderilir. Plastik cilt dokusu, yapay stüdyo ışığı, orantısız vücut/el anatomisi ve yeni nesil difüzyon (Flux/Midjourney) izleri JSON olarak puanlanır (`0–100`), 3. metrik kartında (`3. Gemini Görsel Adli (0 MB RAM)`) şeffaf biçimde gösterilir ve yüksek AI riski (`≥ %65`) durumunda Adaptif Difüzyon Füzyonu ile nihai skora entegre edilir. API anahtarı yoksa veya zaman aşımı olursa sistem hatasız biçimde tamamen yerel modellerle çalışmaya devam eder.
