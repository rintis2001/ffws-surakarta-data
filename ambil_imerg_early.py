"""
Tahap 1 FFWS Surakarta — hujan satelit IMERG Early (V07) untuk DAS_Besar.

Alur:
  1. Cari file IMERG Early setengah-jaman (GPM_3IMERGHHE) untuk N jam terakhir.
  2. Ambil nilai 12 sel grid yang memotong DAS_Besar (bobot luas dari bobot_sel_IMERG_DAS_Besar.csv).
  3. Hitung hujan rata-rata DAS (rata-rata berbobot luas), jumlahkan menjadi hujan jam-jaman (mm).
  4. Tambahkan ke CSV keluaran (tanpa duplikat jam). CSV ini yang dibaca dashboard.

[26 Des 2026] CSV yang sama kini memuat dua kolom tambahan, Mojolaban_mm dan Pabelan_mm: hujan di
dua sel kota yang dipakai RainVal V5.7. Kolom lama tidak berubah.

Keluaran: Psat MENTAH (belum dikoreksi RainVal). Koreksi RainVal adalah Tahap 2.

Login NASA Earthdata TIDAK ditulis di file ini. Script membaca:
  - variabel lingkungan EARTHDATA_USERNAME dan EARTHDATA_PASSWORD (mis. dari GitHub Secrets), atau
  - file ~/.netrc di komputer pemilik akun.

Contoh:
  python ambil_imerg_early.py --jam 24
  python ambil_imerg_early.py --folder-lokal contoh_hdf5   (uji tanpa unduh)
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BOBOT_CSV = os.path.join(HERE, "bobot_sel_IMERG_DAS_Besar.csv")
OUT_CSV = os.path.join(HERE, "Rainfall_satelit_DAS_Besar.csv")
PULIH_CSV = os.path.join(HERE, "pemulihan_20261226.csv")   # nilai asli yang dulu tertimpa kosong
SHORT_NAME = "GPM_3IMERGHHE"   # IMERG Early, setengah-jaman, 0.1°
WIB = dt.timezone(dt.timedelta(hours=7))
MIN_COVER = 0.9                 # sel valid harus mewakili >= 90% luas DAS, jika tidak -> NaN

# [26 Des 2026] Sel kota, sama dengan data latih RainVal V5.7 (GPM_3IMERGDE_07_Early_Mojolaban/Pabelan)
SEL_KOTA = {"Mojolaban_mm": (110.85, -7.55), "Pabelan_mm": (110.75, -7.55)}
KOLOM = ["Time", "Rainfall_mm", "Sumber", "Slot_30mnt"] + list(SEL_KOTA)
JAM_AWAL_KOTA = 48              # pengisian pertama kolom kota
JAM_SUSUL = 72                  # [26 Des 2026] jam kosong dicari dan diisi lagi sampai sejauh ini ke belakang
JAM_LATENSI = 6                 # jam yang lebih baru dari ini wajar belum tersedia

RE_WAKTU = re.compile(r"\.(\d{8})-S(\d{6})-E(\d{6})\.")


def baca_bobot(path=BOBOT_CSV):
    sel = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            sel.append((float(r["lon_pusat"]), float(r["lat_pusat"]), float(r["bobot"])))
    return sel


def waktu_mulai_utc(nama_file):
    m = RE_WAKTU.search(os.path.basename(nama_file))
    if not m:
        raise ValueError(f"Nama file tidak dikenali: {nama_file}")
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=dt.timezone.utc)


def hujan_das_dari_file(path, sel):
    """Rata-rata hujan DAS (mm/jam) dari satu file setengah-jaman IMERG HDF5."""
    with h5py.File(path, "r") as h:
        lon = h["Grid/lon"][:]
        lat = h["Grid/lat"][:]
        p = h["Grid/precipitation"]          # dimensi (time, lon, lat), satuan mm/hr
        nilai, bobot = [], []
        for lo, la, w in sel:
            i = int(np.argmin(np.abs(lon - lo)))
            j = int(np.argmin(np.abs(lat - la)))
            if abs(lon[i] - lo) > 0.051 or abs(lat[j] - la) > 0.051:
                raise ValueError(f"Sel {lo},{la} tidak ditemukan di grid file {path}")
            v = float(p[0, i, j])
            if np.isfinite(v) and v >= 0:      # fill value IMERG negatif (-9999.9)
                nilai.append(v)
                bobot.append(w)
    cover = float(np.sum(bobot))
    if cover < MIN_COVER:
        return float("nan"), cover
    return float(np.dot(nilai, bobot) / cover), cover


def hujan_kota_dari_file(path):
    """Hujan (mm/jam) di dua sel kota dari satu file setengah-jaman."""
    hasil = {}
    with h5py.File(path, "r") as h:
        lon = h["Grid/lon"][:]
        lat = h["Grid/lat"][:]
        p = h["Grid/precipitation"]
        for nama, (lo, la) in SEL_KOTA.items():
            i = int(np.argmin(np.abs(lon - lo)))
            j = int(np.argmin(np.abs(lat - la)))
            if abs(lon[i] - lo) > 0.051 or abs(lat[j] - la) > 0.051:
                raise ValueError(f"Sel {nama} tidak ditemukan di grid file {path}")
            v = float(p[0, i, j])
            hasil[nama] = v if np.isfinite(v) and v >= 0 else float("nan")
    return hasil


def perlu_isi_kota(path=OUT_CSV):
    """Benar bila CSV belum memiliki nilai pada kolom kota."""
    if not os.path.exists(path):
        return True
    with open(path, newline="") as f:
        return not any(r.get(k) for r in csv.DictReader(f) for k in SEL_KOTA)


def jam_susulan(path=OUT_CSV, kini=None):
    """Rentang (jam ke belakang) yang diperlukan untuk mengisi jam kosong tertua dalam JAM_SUSUL jam; 0 bila lengkap.

    Perlu karena GitHub tidak selalu menjalankan jadwal tiap jam; jeda panjang dulu meninggalkan jam kosong."""
    kini = (kini or dt.datetime.now(dt.timezone.utc)).astimezone(WIB).replace(minute=0, second=0, microsecond=0)
    lengkap = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            lengkap = {r["Time"] for r in csv.DictReader(f) if all(r.get(k) for k in ["Rainfall_mm", *SEL_KOTA])}
    for mundur in range(JAM_SUSUL - 1, JAM_LATENSI, -1):
        if (kini - dt.timedelta(hours=mundur)).strftime("%Y-%m-%dT%H:00:00+07:00") not in lengkap:
            return mundur + 1           # +1: waktu di CSV adalah akhir jam, unduhan dimulai dari awal jam
    return 0


def unduh(jam):
    import earthaccess
    auth = earthaccess.login(strategy="environment") if os.getenv("EARTHDATA_USERNAME") \
        else earthaccess.login(strategy="netrc")
    if not auth.authenticated:
        sys.exit("Login Earthdata gagal. Periksa EARTHDATA_USERNAME/PASSWORD atau ~/.netrc")
    akhir = dt.datetime.now(dt.timezone.utc)
    # [perbaikan 26 Des 2026] Mulai tepat di awal jam, supaya jam pertama selalu punya dua slot 30 menit.
    awal = (akhir - dt.timedelta(hours=jam)).replace(minute=0, second=0, microsecond=0)
    hasil = earthaccess.search_data(
        short_name=SHORT_NAME,
        temporal=(awal.strftime("%Y-%m-%dT%H:%M:%S"), akhir.strftime("%Y-%m-%dT%H:%M:%S")),
        bounding_box=(110.4, -7.7, 110.9, -7.4),
    )
    folder = os.path.join(HERE, "_unduhan")
    os.makedirs(folder, exist_ok=True)
    return earthaccess.download(hasil, folder)


def agregasi_jam(rekaman):
    """rekaman: list (waktu_mulai_utc, mm/jam). Dua slot 30 menit -> hujan 1 jam (mm)."""
    per_jam = {}
    for t, v in rekaman:
        kunci = t.replace(minute=0, second=0)
        per_jam.setdefault(kunci, []).append(v)
    hasil = []
    for t in sorted(per_jam):
        vs = per_jam[t]
        lengkap = len(vs) == 2 and all(np.isfinite(vs))
        mm = sum(v * 0.5 for v in vs) if lengkap else float("nan")
        # Waktu dicatat sebagai AKHIR periode, dalam WIB
        hasil.append(((t + dt.timedelta(hours=1)).astimezone(WIB), mm, len(vs)))
    return hasil


def tulis_csv(baris, path=OUT_CSV, kota=None):
    lama = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                lama[r["Time"]] = r
    for t, mm, n in baris:
        key = t.strftime("%Y-%m-%dT%H:%M:00+07:00")   # ISO + zona WIB, terbaca benar oleh dashboard
        # [perbaikan 26 Des 2026] Jam yang sudah terisi tidak boleh ditimpa oleh jam yang belum lengkap.
        if not np.isfinite(mm) and lama.get(key, {}).get("Rainfall_mm"):
            continue
        lama[key] = {
            "Time": key,
            "Rainfall_mm": "" if not np.isfinite(mm) else f"{mm:.2f}",
            "Sumber": "IMERG Early V07 (mentah, belum RainVal)",
            "Slot_30mnt": n,
            **{k: lama.get(key, {}).get(k) or "" for k in SEL_KOTA},
        }
    # [26 Des 2026] Kolom kota; nilai yang sudah terisi tidak ditimpa oleh jam yang belum lengkap.
    for nama, isi in (kota or {}).items():
        for t, mm, _ in isi:
            key = t.strftime("%Y-%m-%dT%H:%M:00+07:00")
            if np.isfinite(mm) and key in lama:
                lama[key][nama] = f"{mm:.2f}"
    # [perbaikan 26 Des 2026] Isi kembali jam kosong dari nilai asli pada riwayat repositori.
    if os.path.exists(PULIH_CSV):
        with open(PULIH_CSV, newline="") as f:
            for r in csv.DictReader(f):
                if not lama.get(r["Time"], {}).get("Rainfall_mm"):
                    lama[r["Time"]] = {**{k: lama.get(r["Time"], {}).get(k) or "" for k in SEL_KOTA}, **r}
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KOLOM, restval="", extrasaction="ignore")
        w.writeheader()
        for k in sorted(lama):
            w.writerow(lama[k])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jam", type=int, default=24, help="rentang waktu ke belakang (jam)")
    ap.add_argument("--folder-lokal", help="pakai file HDF5 yang sudah ada (tanpa unduh)")
    ap.add_argument("--out", default=OUT_CSV)
    a = ap.parse_args()

    sel = baca_bobot()
    if perlu_isi_kota(a.out):
        a.jam = max(a.jam, JAM_AWAL_KOTA)
    if not a.folder_lokal:
        susul = jam_susulan(a.out)
        if susul > a.jam:
            print(f"Ada jam kosong: rentang unduh diperpanjang dari {a.jam} menjadi {susul} jam")
            a.jam = susul
    files = sorted(glob.glob(os.path.join(a.folder_lokal, "*.HDF5"))) if a.folder_lokal else unduh(a.jam)
    if not files:
        print("Tidak ada file IMERG Early pada rentang ini (latensi ~4 jam).")
        return
    rekaman, kota = [], {k: [] for k in SEL_KOTA}
    for fp in files:
        v, cover = hujan_das_dari_file(fp, sel)
        rekaman.append((waktu_mulai_utc(fp), v))
        for k, q in hujan_kota_dari_file(fp).items():
            kota[k].append((waktu_mulai_utc(fp), q))
    out = tulis_csv(agregasi_jam(rekaman), a.out, {k: agregasi_jam(v) for k, v in kota.items()})
    print(f"{len(files)} file diproses -> {out}")


if __name__ == "__main__":
    main()
