r"""KVKK Uyumlu Anonim Canlı Analiz Günlüğü (Supabase PostgREST + Çevrimdışı SQLite Yedekli).
Hiçbir ham görsel, yüz karesi veya dosya adı saklanmaz; yalnızca anonim skorlar ve işlem süresi (ms) kaydedilir."""
import os
import json
import sqlite3
import urllib.request
import urllib.error
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_YOL = os.path.join(BASE_DIR, "results", "analiz_kayitlari.db")


def _sqlite_hazirla():
    os.makedirs(os.path.dirname(DB_YOL), exist_ok=True)
    with sqlite3.connect(DB_YOL, timeout=5.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analiz_kayitlari (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tarih TEXT NOT NULL,
                gorsel_turu TEXT NOT NULL,
                yuz_skoru REAL NOT NULL,
                tam_gorsel_skoru REAL NOT NULL,
                anatomi_skoru REAL NOT NULL,
                nihai_skor REAL NOT NULL,
                nihai_karar TEXT NOT NULL,
                islem_suresi_ms REAL NOT NULL
            )
            """
        )
        conn.commit()


def _supabase_bilgileri():
    url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    key = (
        os.environ.get("SUPABASE_KEY", "").strip()
        or os.environ.get("SUPABASE_ANON_KEY", "").strip()
    )
    return url, key


def analiz_kaydi_ekle(
    gorsel_turu: str,
    yuz_skoru: float,
    tam_gorsel_skoru: float,
    anatomi_skoru: float,
    nihai_skor: float,
    nihai_karar: str,
    islem_suresi_ms: float,
) -> dict:
    """Anonim analiz sonucunu varsa Supabase'e, her durumda yerel SQLite tablosuna kaydeder.
    İnternet veya Supabase bağlantısı yoksa hata vermeden çevrimdışı modda çalışır."""
    tarih_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    kayit = {
        "tarih": tarih_str,
        "gorsel_turu": str(gorsel_turu),
        "yuz_skoru": round(float(yuz_skoru), 4),
        "tam_gorsel_skoru": round(float(tam_gorsel_skoru), 4),
        "anatomi_skoru": round(float(anatomi_skoru), 4),
        "nihai_skor": round(float(nihai_skor), 4),
        "nihai_karar": str(nihai_karar),
        "islem_suresi_ms": round(float(islem_suresi_ms), 2),
    }

    supabase_durum = "Çevrimdışı / Yerel SQLite"
    sb_url, sb_key = _supabase_bilgileri()
    if sb_url and sb_key:
        try:
            endpoint = f"{sb_url}/rest/v1/analiz_kayitlari"
            veri_bytes = json.dumps(kayit).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=veri_bytes,
                method="POST",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {sb_key}",
                    "Content-Type": "application/json",
                    "Prefer": "return=minimal",
                },
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if resp.status in (200, 201, 204):
                    supabase_durum = "Supabase Bulut + Yerel SQLite"
        except Exception:
            supabase_durum = "Çevrimdışı Yedek (Yerel SQLite)"

    try:
        _sqlite_hazirla()
        with sqlite3.connect(DB_YOL, timeout=5.0) as conn:
            conn.execute(
                """
                INSERT INTO analiz_kayitlari
                (tarih, gorsel_turu, yuz_skoru, tam_gorsel_skoru, anatomi_skoru, nihai_skor, nihai_karar, islem_suresi_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kayit["tarih"],
                    kayit["gorsel_turu"],
                    kayit["yuz_skoru"],
                    kayit["tam_gorsel_skoru"],
                    kayit["anatomi_skoru"],
                    kayit["nihai_skor"],
                    kayit["nihai_karar"],
                    kayit["islem_suresi_ms"],
                ),
            )
            conn.commit()
    except Exception:
        pass

    return {"kayit": kayit, "mod": supabase_durum}


def analiz_istatistiklerini_getir(limit: int = 100) -> dict:
    """Supabase veya yerel SQLite üzerinden anonim sergi test istatistiklerini döndürür."""
    satirlar = []
    kaynak_mod = "Yerel SQLite (Çevrimdışı Uyumlu)"
    sb_url, sb_key = _supabase_bilgileri()

    if sb_url and sb_key:
        try:
            endpoint = f"{sb_url}/rest/v1/analiz_kayitlari?select=tarih,gorsel_turu,yuz_skoru,tam_gorsel_skoru,anatomi_skoru,nihai_skor,nihai_karar,islem_suresi_ms&order=id.desc&limit={int(limit)}"
            req = urllib.request.Request(
                endpoint,
                method="GET",
                headers={
                    "apikey": sb_key,
                    "Authorization": f"Bearer {sb_key}",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if resp.status == 200:
                    satirlar = json.loads(resp.read().decode("utf-8"))
                    kaynak_mod = "Supabase Bulut Veritabanı (Canlı)"
        except Exception:
            satirlar = []

    if not satirlar:
        try:
            _sqlite_hazirla()
            with sqlite3.connect(DB_YOL, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    """
                    SELECT tarih, gorsel_turu, yuz_skoru, tam_gorsel_skoru, anatomi_skoru,
                           nihai_skor, nihai_karar, islem_suresi_ms
                    FROM analiz_kayitlari
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                )
                satirlar = [dict(r) for r in cur.fetchall()]
        except Exception:
            satirlar = []

    toplam = len(satirlar)
    if toplam == 0:
        return {
            "toplam": 0,
            "sahte_sayisi": 0,
            "gercek_sayisi": 0,
            "sahte_orani": 0.0,
            "ort_sure_ms": 0.0,
            "yuzlu_sayisi": 0,
            "yuzsuz_sayisi": 0,
            "kayitlar": [],
            "kaynak_mod": kaynak_mod,
        }

    sahte_sayisi = sum(1 for r in satirlar if float(r.get("nihai_skor", 0.0)) >= 0.5)
    gercek_sayisi = toplam - sahte_sayisi
    ort_sure_ms = sum(float(r.get("islem_suresi_ms", 0.0)) for r in satirlar) / toplam
    yuzlu_sayisi = sum(1 for r in satirlar if r.get("gorsel_turu") == "Yüzlü")
    yuzsuz_sayisi = toplam - yuzlu_sayisi

    return {
        "toplam": toplam,
        "sahte_sayisi": sahte_sayisi,
        "gercek_sayisi": gercek_sayisi,
        "sahte_orani": (sahte_sayisi / toplam) * 100.0,
        "ort_sure_ms": ort_sure_ms,
        "yuzlu_sayisi": yuzlu_sayisi,
        "yuzsuz_sayisi": yuzsuz_sayisi,
        "kayitlar": satirlar,
        "kaynak_mod": kaynak_mod,
    }


def analiz_kayitlarini_sifirla() -> bool:
    """Yerel SQLite analiz_kayitlari tablosundaki tüm kayıtları temizler."""
    try:
        _sqlite_hazirla()
        with sqlite3.connect(DB_YOL, timeout=5.0) as conn:
            conn.execute("DELETE FROM analiz_kayitlari")
            conn.commit()
        return True
    except Exception:
        return False
