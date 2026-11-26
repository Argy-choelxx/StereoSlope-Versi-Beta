# =====================================================================
#  STEREOSLOPE - Analisis Kinematik Potensi Longsor Lereng Batuan
#  TIMD - Project Akhir
#
#  Cara menjalankan (terminal VS Code):
#      pip install streamlit pandas matplotlib numpy
#      streamlit run app.py
# =====================================================================

# ===== TAHAP 0: IMPORT & KONFIGURASI =====
# Library yang dipakai: pandas (tabel), numpy (hitungan sudut),
# matplotlib (grafik/stereonet), streamlit (antarmuka web).
import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import streamlit as st

st.set_page_config(page_title="StereoSlope", page_icon="⛰️", layout="wide")

KOLOM_WAJIB = ["Jenis", "DipDir", "Dip"]
WARNA = {"Aman": "#2e9e5b", "Planar": "#d62728",
         "Toppling": "#ff7f0e", "Wedge": "#7b3fbf"}


# ===== TAHAP 1: INPUT DATA =====
# Data sintetik: pengukuran bidang diskontinuitas (kekar, perlapisan, sesar)
# di beberapa stasiun. Sengaja dibuat "kotor" (kosong, di luar rentang,
# salah ketik, duplikat) supaya tahap cleaning benar-benar bekerja.
def buat_data_sintetik(n=120, seed=42):
    rng = np.random.default_rng(seed)
    # (jenis, dipdir rata2, sd, dip rata2, sd, proporsi)
    himpunan = [
        ("Perlapisan", 290, 10, 28, 5, 0.35),   # miring ke dalam lereng (relatif aman)
        ("Kekar",      200, 10, 85, 4, 0.20),   # kekar curam, oblik terhadap lereng
        ("Kekar",      305, 8, 78, 4, 0.20),    # curam, miring berlawanan lereng (toppling)
        ("Kekar",      125, 8, 45, 5, 0.15),    # searah lereng (planar)
        ("Sesar",      40, 10, 80, 5, 0.10),
    ]
    pilih = rng.choice(len(himpunan), size=n, p=[h[5] for h in himpunan])
    baris = []
    for i, k in enumerate(pilih):
        jenis, dd, sdd, dp, sdp, _ = himpunan[k]
        dip = float(np.clip(rng.normal(dp, sdp), 5, 89))
        baris.append({
            "ID": f"D{i+1:03d}",
            "Stasiun": str(rng.choice(["ST-1", "ST-2", "ST-3"])),
            "Jenis": jenis,
            "DipDir": rng.normal(dd, sdd) % 360,
            "Dip": dip,
            "Spasi_cm": max(2.0, rng.normal(60 - 0.5 * dip, 8)),
        })
    df = pd.DataFrame(baris).round(1)
    df = df.astype({"DipDir": object, "Dip": object, "Spasi_cm": object})

    # menyisipkan "kotoran" pada 15% baris
    kotor = rng.choice(n, size=int(n * 0.15), replace=False)
    for m, r in enumerate(kotor):
        if m % 5 == 0:
            df.loc[r, "Dip"] = np.nan
        elif m % 5 == 1:
            df.loc[r, "DipDir"] = float(rng.choice([400, -15, 361]))
        elif m % 5 == 2:
            df.loc[r, "Dip"] = float(rng.choice([95, 120, -5]))
        elif m % 5 == 3:
            df.loc[r, "Jenis"] = str(rng.choice(["kekar ", "KEKAR", "perlapisan", "Sesar "]))
        else:
            df.loc[r, "DipDir"] = str(df.loc[r, "DipDir"]).replace(".", ",")
    # 3 baris duplikat
    df = pd.concat([df, df.sample(3, random_state=seed)], ignore_index=True)
    return df


# ===== TAHAP 2: CLEANING DATA =====
# Setiap langkah dicatat ke log: berapa baris dibuang dan berapa tersisa.
def bersihkan_data(df_mentah):
    d = df_mentah.copy()
    log = [("Data mentah", 0, len(d))]

    def catat(langkah, sebelum):
        log.append((langkah, sebelum - len(d), len(d)))

    # kolom opsional dilengkapi bila tidak ada
    if "ID" not in d.columns:
        d.insert(0, "ID", [f"D{i+1:03d}" for i in range(len(d))])
    if "Stasiun" not in d.columns:
        d["Stasiun"] = "-"
    if "Spasi_cm" not in d.columns:
        d["Spasi_cm"] = np.nan
    d["Stasiun"] = d["Stasiun"].astype(str).str.strip()

    # a. rapikan teks jenis bidang ("kekar ", "KEKAR" -> "Kekar")
    d["Jenis"] = d["Jenis"].astype(str).str.strip().str.title()
    d["Jenis"] = d["Jenis"].replace({"Nan": "Tidak Diketahui",
                                     "None": "Tidak Diketahui",
                                     "": "Tidak Diketahui"})
    # b. angka: koma desimal -> titik, teks aneh -> NaN
    for kol in ["DipDir", "Dip", "Spasi_cm"]:
        d[kol] = pd.to_numeric(
            d[kol].astype(str).str.replace(",", ".", regex=False), errors="coerce")

    # c. buang duplikat
    n = len(d); d = d.drop_duplicates(); catat("Hapus duplikat", n)
    # d. buang baris yang DipDir/Dip-nya kosong
    n = len(d); d = d.dropna(subset=["DipDir", "Dip"]); catat("Hapus data kosong", n)
    # e. 360 = 0, lalu buang nilai di luar rentang (DipDir 0-360, Dip 0-90)
    d.loc[d["DipDir"] == 360, "DipDir"] = 0
    n = len(d)
    d = d[d["DipDir"].between(0, 360, inclusive="left") & d["Dip"].between(0, 90)]
    catat("Hapus nilai di luar rentang", n)
    # f. spasi tidak masuk akal (<= 0) dikosongkan, barisnya tetap dipakai
    d.loc[d["Spasi_cm"] <= 0, "Spasi_cm"] = np.nan
    return d.reset_index(drop=True), pd.DataFrame(
        log, columns=["Langkah", "Baris dibuang", "Baris tersisa"])


# ===== TAHAP 3: STATISTIK =====
# Orientasi itu data melingkar, jadi rata-ratanya dihitung dengan
# penjumlahan vektor (bukan rata-rata biasa). k = konsentrasi Fisher.
def normal_atas(dd, dip):
    """Vektor normal bidang (E, N, Up) dari dip direction & dip."""
    dd, dip = np.radians(np.asarray(dd, float)), np.radians(np.asarray(dip, float))
    return np.column_stack([np.sin(dip) * np.sin(dd),
                            np.sin(dip) * np.cos(dd),
                            np.cos(dip)])


def statistik_orientasi(dd, dip):
    n = normal_atas(dd, dip)
    jml = len(n)
    s = n.sum(axis=0)
    R = np.linalg.norm(s)
    rata_dip = np.degrees(np.arccos(np.clip(s[2] / R, -1, 1)))
    rata_dd = np.degrees(np.arctan2(s[0], s[1])) % 360
    k = (jml - 1) / (jml - R) if jml > 1 and (jml - R) > 1e-9 else np.inf
    return rata_dd, rata_dip, k


# ===== TAHAP 4: ANALISIS KINEMATIK (planar, wedge, toppling) =====
def selisih_sudut(a, b):
    return (a - b + 180) % 360 - 180


def uji_kinematik(d, lereng_dd, lereng_dip, phi, batas):
    """Mengembalikan (status tiap bidang, tabel wedge kritis)."""
    dd, dip = d["DipDir"].to_numpy(), d["Dip"].to_numpy()

    # Planar: bidang menghadap searah lereng, lebih landai dari lereng,
    # tapi lebih curam dari sudut gesek.
    planar = ((np.abs(selisih_sudut(dd, lereng_dd)) <= batas)
              & (dip < lereng_dip) & (dip > phi))
    # Toppling: bidang curam yang miring berlawanan arah lereng
    # (kriteria Goodman & Bray: 90 - dip <= sudut lereng - phi).
    toppling = ((np.abs(selisih_sudut(dd, lereng_dd + 180)) <= batas)
                & ((90 - dip) <= (lereng_dip - phi)))

    # Wedge: setiap pasangan bidang berpotongan membentuk garis.
    # Garis itu kritis bila muncul di muka lereng (daylight) dan
    # plunge-nya di antara phi dan kemiringan semu lereng.
    n = normal_atas(dd, dip)
    i, j = np.triu_indices(len(n), k=1)
    garis = np.cross(n[i], n[j])
    panjang = np.linalg.norm(garis, axis=1)
    ok = panjang > 0.1                      # buang bidang yang hampir sejajar
    i, j, garis, panjang = i[ok], j[ok], garis[ok], panjang[ok]
    garis = garis / panjang[:, None]
    garis[garis[:, 2] > 0] *= -1            # arahkan garis ke bawah
    arah = np.degrees(np.arctan2(garis[:, 0], garis[:, 1])) % 360
    plunge = np.degrees(np.arcsin(np.clip(-garis[:, 2], 0, 1)))
    cosa = np.cos(np.radians(arah - lereng_dd))
    semu = np.degrees(np.arctan(np.tan(np.radians(lereng_dip)) * cosa))
    kritis = (cosa > 0) & (plunge > phi) & (plunge < semu)

    # Sebuah bidang ditandai "Wedge" bila minimal 50% pasangannya membentuk
    # baji kritis (supaya satu pasangan kebetulan tidak menandai semuanya).
    total = np.bincount(np.r_[i, j], minlength=len(d))
    krit = np.bincount(np.r_[i[kritis], j[kritis]], minlength=len(d))
    terlibat = (total > 0) & (krit >= 0.5 * np.maximum(total, 1))

    status = []
    for a, b, c in zip(planar, toppling, terlibat):
        s = [nama for nama, f in (("Planar", a), ("Toppling", b), ("Wedge", c)) if f]
        status.append("+".join(s) if s else "Aman")

    ids = d["ID"].to_numpy()
    wedge = pd.DataFrame({"Bidang_1": ids[i][kritis], "Bidang_2": ids[j][kritis],
                          "Arah_perpotongan": arah[kritis].round(1),
                          "Plunge": plunge[kritis].round(1)})
    return status, wedge


def kurva_sensitivitas(d, lereng_dd, phi, batas):
    """Persentase bidang kritis untuk berbagai sudut lereng (30-85 derajat)."""
    sudut = np.arange(30, 90, 5)
    persen = []
    for s in sudut:
        status, _ = uji_kinematik(d, lereng_dd, s, phi, batas)
        persen.append(100 * np.mean(np.array(status) != "Aman"))
    return sudut, np.array(persen)


# ===== TAHAP 5: VISUALISASI =====
# Proyeksi stereonet sama-luas (Schmidt), belahan bawah.
def proyeksi(v):
    v = np.atleast_2d(v).astype(float)
    v = np.where(v[:, [2]] > 0, -v, v)
    r = np.sqrt(1 - v[:, 2])
    return v[:, 0] / r, v[:, 1] / r


def kutub(dd, dip):
    return -normal_atas(dd, dip)


def lingkaran_besar(dd, dip, n=90):
    d, p = np.radians(dd), np.radians(dip)
    jurus = np.array([-np.cos(d), np.sin(d), 0])
    miring = np.array([np.sin(d) * np.cos(p), np.cos(d) * np.cos(p), -np.sin(p)])
    t = np.linspace(0, np.pi, n)[:, None]
    return proyeksi(np.cos(t) * jurus + np.sin(t) * miring)


def warna_status(s):
    return WARNA[s.split("+")[0]]


def gambar_stereonet(hasil, wedge_k, lereng_dd, lereng_dip, phi, mode):
    fig, ax = plt.subplots(figsize=(9, 7))

    # zona kritis (daylight envelope): plunge antara phi dan kemiringan semu
    g = np.linspace(-1, 1, 400)
    X, Y = np.meshgrid(g, g)
    r = np.sqrt(X ** 2 + Y ** 2)
    plunge = 90 - np.degrees(2 * np.arcsin(np.clip(r / np.sqrt(2), 0, 1)))
    cosa = np.cos(np.radians(np.degrees(np.arctan2(X, Y)) - lereng_dd))
    semu = np.degrees(np.arctan(np.tan(np.radians(lereng_dip)) * cosa))
    zona = (r <= 1) & (cosa > 0) & (plunge > phi) & (plunge < semu)
    if zona.any():
        ax.contourf(X, Y, zona.astype(float), levels=[0.5, 1.5],
                    colors=["#f4b6b6"], alpha=0.6)

    # lingkaran luar & garis bantu
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.sin(t), np.cos(t), "k", lw=1.5)
    ax.plot([0, 0], [-1, 1], "k", lw=0.3)
    ax.plot([-1, 1], [0, 0], "k", lw=0.3)
    for teks, (x, y) in {"N": (0, 1.06), "E": (1.06, 0), "S": (0, -1.1), "W": (-1.1, 0)}.items():
        ax.text(x, y, teks, ha="center", va="center", fontweight="bold")

    # lingkaran gesek (small circle) & bidang lereng
    p = np.radians(phi)
    vg = np.column_stack([np.cos(p) * np.sin(t), np.cos(p) * np.cos(t),
                          -np.sin(p) * np.ones_like(t)])
    ax.plot(*proyeksi(vg), color="#1f77b4", ls=":", lw=1.8)
    ax.plot(*lingkaran_besar(lereng_dd, lereng_dip), "k--", lw=2)

    # bidang-bidang diskontinuitas (kutub atau great circle)
    if mode.startswith("Bidang") and len(hasil) <= 150:
        for b in hasil.itertuples():
            ax.plot(*lingkaran_besar(b.DipDir, b.Dip), color=warna_status(b.Status),
                    lw=0.8, alpha=0.7)
    else:
        x, y = proyeksi(kutub(hasil["DipDir"].to_numpy(), hasil["Dip"].to_numpy()))
        ax.scatter(x, y, c=[warna_status(s) for s in hasil["Status"]], s=30,
                   edgecolors="k", linewidths=0.4, zorder=3)

    # titik perpotongan wedge yang kritis
    if len(wedge_k):
        w = wedge_k.head(400)
        a, pl = np.radians(w["Arah_perpotongan"]), np.radians(w["Plunge"])
        vw = np.column_stack([np.cos(pl) * np.sin(a), np.cos(pl) * np.cos(a), -np.sin(pl)])
        ax.scatter(*proyeksi(vw), marker="^", c=WARNA["Wedge"], s=22,
                   edgecolors="k", linewidths=0.3, zorder=4)

    handles = [Patch(color="#f4b6b6", label="Zona kritis (daylight envelope)"),
               Line2D([], [], color="k", ls="--", label=f"Bidang lereng ({lereng_dd}°/{lereng_dip}°)"),
               Line2D([], [], color="#1f77b4", ls=":", label=f"Lingkaran gesek (φ={phi}°)")]
    for nama, w_ in WARNA.items():
        handles.append(Line2D([], [], marker="o", color="w", markerfacecolor=w_,
                              markeredgecolor="k", markersize=8, label=nama))
    handles.append(Line2D([], [], marker="^", color="w", markerfacecolor=WARNA["Wedge"],
                          markeredgecolor="k", markersize=8, label="Perpotongan wedge kritis"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.axis("off")
    ax.set_title("Stereonet Sama-Luas (belahan bawah)")
    fig.tight_layout()
    return fig


def gambar_statistik(d):
    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ax1.set_theta_zero_location("N")
    ax1.set_theta_direction(-1)
    h, e = np.histogram(d["DipDir"], bins=np.arange(0, 361, 15))
    ax1.bar(np.radians(e[:-1] + 7.5), h, width=np.radians(15),
            color="#4c72b0", edgecolor="k")
    ax1.set_title("Diagram mawar - Dip Direction", pad=12)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.hist(d["Dip"], bins=np.arange(0, 95, 5), color="#55a868", edgecolor="k")
    ax2.set_xlabel("Dip (°)")
    ax2.set_ylabel("Jumlah bidang")
    ax2.set_title("Histogram Dip")
    fig.tight_layout()
    return fig


def gambar_sensitivitas(sudut, persen, lereng_dip):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(sudut, persen, "o-", color="#d62728")
    ax.axhline(10, color="gray", ls="--", lw=1)
    ax.axvline(lereng_dip, color="k", ls=":", lw=1.5)
    ax.set_xlabel("Sudut lereng (°)")
    ax.set_ylabel("Bidang kritis (%)")
    ax.set_title("Sensitivitas: sudut lereng vs potensi longsor")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ===== TAHAP 6: INTERPRETASI GEOLOGI =====
# Hasil angka diterjemahkan otomatis menjadi kesimpulan & rekomendasi.
def interpretasi(hasil, wedge_k, lereng_dip, phi):
    n = len(hasil)
    kritis = int((hasil["Status"] != "Aman").sum())
    persen = 100 * kritis / n
    tingkat = "RENDAH" if persen < 10 else "SEDANG" if persen < 30 else "TINGGI"
    out = [f"**Tingkat potensi longsor kinematik: {tingkat}** "
           f"({kritis} dari {n} bidang kritis, {persen:.0f}%)."]
    if lereng_dip <= phi:
        out.append("Sudut lereng tidak melebihi sudut gesek batuan, sehingga "
                   "secara kinematik lereng relatif stabil.")
        return out

    sub = hasil[hasil["Status"].str.contains("Planar")]
    if len(sub):
        out.append(f"🔴 **Longsor planar**: {len(sub)} bidang, dominan **{sub['Jenis'].mode()[0]}** "
                   f"(rata-rata dip {sub['Dip'].mean():.0f}°). Bidang ini menghadap searah lereng "
                   f"dan muncul di muka lereng sehingga bisa meluncur. Saran: landaikan lereng "
                   f"mendekati dip bidang, pasang rock bolt tegak lurus bidang, dan buat drainase.")
    sub = hasil[hasil["Status"].str.contains("Toppling")]
    if len(sub):
        out.append(f"🟠 **Toppling (gulingan)**: {len(sub)} bidang, dominan **{sub['Jenis'].mode()[0]}** "
                   f"(rata-rata dip {sub['Dip'].mean():.0f}°). Kolom batuan curam yang miring ke dalam "
                   f"lereng berpotensi menggulingkan diri. Saran: kurangi tinggi lereng, buat bench, "
                   f"dan lakukan scaling pada blok yang lepas.")
    if len(wedge_k):
        out.append(f"🟣 **Wedge (baji)**: {len(wedge_k)} pasangan bidang membentuk baji kritis "
                   f"(rata-rata plunge perpotongan {wedge_k['Plunge'].mean():.0f}°). "
                   f"Saran: identifikasi pasangan bidang paling dominan, lalu perkuat dengan "
                   f"rock bolt atau shotcrete pada zona baji.")
    if kritis == 0:
        out.append("Tidak ada bidang yang memenuhi kriteria longsor planar, wedge, maupun toppling.")
    return out


# ===== TAHAP 7: ANTARMUKA STREAMLIT =====
st.title("⛰️ StereoSlope")
st.caption("Analisis kinematik potensi longsor lereng batuan (planar, wedge, toppling) "
           "berbasis stereonet.")

# --- Sidebar: sumber data ---
st.sidebar.header("⚙️ Data & Parameter")
sumber = st.sidebar.radio("Sumber data", ["Data sintetik", "Upload CSV"])
if sumber == "Data sintetik":
    n_data = st.sidebar.slider("Jumlah pengukuran", 40, 300, 120, 10)
    seed = st.sidebar.number_input("Seed acak", 0, 9999, 42)
    df_mentah = buat_data_sintetik(n_data, int(seed))
else:
    file = st.sidebar.file_uploader(
        "CSV (kolom wajib: Jenis, DipDir, Dip; opsional: ID, Stasiun, Spasi_cm)", type=["csv"])
    if file is None:
        st.info("Upload file CSV di sidebar, atau pilih **Data sintetik** untuk mencoba.")
        st.stop()
    try:
        df_mentah = pd.read_csv(file, sep=None, engine="python")
    except Exception as e:
        st.error(f"File tidak bisa dibaca: {e}")
        st.stop()
    kurang = [k for k in KOLOM_WAJIB if k not in df_mentah.columns]
    if kurang:
        st.error(f"Kolom wajib tidak ditemukan: {', '.join(kurang)}. "
                 f"Kolom di file Anda: {', '.join(map(str, df_mentah.columns))}")
        st.stop()

bersih, log = bersihkan_data(df_mentah)
if bersih.empty:
    st.error("Semua baris terbuang saat cleaning. Periksa isi dan rentang data Anda.")
    st.stop()

# --- Sidebar: parameter lereng & filter ---
lereng_dd = st.sidebar.slider("Dip direction lereng (°)", 0, 359, 120)
lereng_dip = st.sidebar.slider("Sudut lereng (°)", 10, 89, 60)
phi = st.sidebar.slider("Sudut gesek dalam φ (°)", 10, 45, 30)
batas = st.sidebar.slider("Batas lateral planar/toppling (±°)", 10, 30, 20)
semua_jenis = sorted(bersih["Jenis"].unique())
semua_stasiun = sorted(bersih["Stasiun"].unique())
jenis_pilih = st.sidebar.multiselect("Filter jenis bidang", semua_jenis, default=semua_jenis)
stasiun_pilih = st.sidebar.multiselect("Filter stasiun", semua_stasiun, default=semua_stasiun)

d = bersih[bersih["Jenis"].isin(jenis_pilih) & bersih["Stasiun"].isin(stasiun_pilih)]
d = d.reset_index(drop=True)
if d.empty:
    st.warning("Tidak ada data yang cocok dengan filter. Pilih minimal satu jenis dan satu stasiun.")
    st.stop()

status, wedge_k = uji_kinematik(d, lereng_dd, lereng_dip, phi, batas)
hasil = d.assign(Status=status)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Input Data", "2️⃣ Cleaning", "3️⃣ Statistik",
     "4️⃣ Stereonet & Analisis", "5️⃣ Interpretasi & Ekspor"])

# --- Tab 1: input data ---
with tab1:
    st.subheader("Data mentah")
    st.dataframe(df_mentah.astype(str))  # astype(str): data mentah bertipe campur
    st.caption(f"{len(df_mentah)} baris. Kolom: ID, Stasiun, Jenis, DipDir (dip direction), "
               "Dip, Spasi_cm (spasi antar bidang).")
    st.download_button("⬇️ Unduh data mentah (CSV)",
                       df_mentah.to_csv(index=False).encode("utf-8"), "data_mentah.csv")

# --- Tab 2: cleaning ---
with tab2:
    st.subheader("Log cleaning")
    st.dataframe(log)
    c1, c2 = st.columns(2)
    c1.metric("Baris mentah", len(df_mentah))
    c2.metric("Baris bersih", len(bersih), delta=len(bersih) - len(df_mentah))
    st.subheader("Data bersih")
    st.dataframe(bersih)

# --- Tab 3: statistik ---
with tab3:
    st.subheader("Statistik deskriptif")
    st.dataframe(d[["DipDir", "Dip", "Spasi_cm"]].describe().round(2))

    st.subheader("Orientasi rata-rata per jenis bidang (statistik vektor)")
    baris = []
    for jenis, g in d.groupby("Jenis"):
        mdd, mdp, k = statistik_orientasi(g["DipDir"].to_numpy(), g["Dip"].to_numpy())
        baris.append({"Jenis": jenis, "N": len(g), "Rata-rata DipDir": round(mdd, 1),
                      "Rata-rata Dip": round(mdp, 1),
                      "Konsentrasi Fisher (k)": round(k, 1) if np.isfinite(k) else np.nan})
    st.dataframe(pd.DataFrame(baris))
    st.caption("k besar berarti orientasi bidang mengumpul rapat (satu set yang konsisten).")

    st.subheader("Korelasi")
    korelasi = d[["DipDir", "Dip", "Spasi_cm"]].corr()
    st.dataframe(korelasi.style.background_gradient(cmap="coolwarm", vmin=-1, vmax=1).format("{:.2f}"))
    r = korelasi.loc["Dip", "Spasi_cm"]
    if np.isfinite(r):
        arah_k = "negatif" if r < 0 else "positif"
        st.caption(f"Korelasi Dip-Spasi r = {r:.2f} ({arah_k}): "
                   + ("semakin curam bidang, semakin rapat spasinya." if r < -0.3 else
                      "semakin curam bidang, semakin renggang spasinya." if r > 0.3 else
                      "hubungan keduanya lemah."))
    fig_s = gambar_statistik(d)
    st.pyplot(fig_s)
    plt.close(fig_s)

# --- Tab 4: stereonet & analisis ---
with tab4:
    n_planar = int(hasil["Status"].str.contains("Planar").sum())
    n_top = int(hasil["Status"].str.contains("Toppling").sum())
    n_wedge = len(wedge_k)
    persen = 100 * (hasil["Status"] != "Aman").mean()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total bidang", len(hasil))
    m2.metric("Planar", n_planar)
    m3.metric("Toppling", n_top)
    m4.metric("Wedge (pasangan)", n_wedge)
    m5.metric("Bidang kritis", f"{persen:.0f}%")
    if lereng_dip <= phi:
        st.warning("Sudut lereng ≤ sudut gesek: lereng stabil secara kinematik.")

    mode = st.radio("Tampilan bidang", ["Kutub (pole)", "Bidang (great circle)"], horizontal=True)
    fig_st = gambar_stereonet(hasil, wedge_k, lereng_dd, lereng_dip, phi, mode)
    st.pyplot(fig_st)
    png = io.BytesIO()
    fig_st.savefig(png, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig_st)

    st.subheader("Sensitivitas sudut lereng")
    sudut, pct = kurva_sensitivitas(d, lereng_dd, phi, batas)
    fig_k = gambar_sensitivitas(sudut, pct, lereng_dip)
    st.pyplot(fig_k)
    plt.close(fig_k)
    rek = None
    for s_, p_ in zip(sudut, pct):
        if p_ <= 10:
            rek = int(s_)
        else:
            break
    if rek:
        st.success(f"Sudut lereng maksimum yang menjaga bidang kritis ≤ 10%: sekitar **{rek}°**.")
    else:
        st.error("Pada semua sudut yang diuji, bidang kritis masih di atas 10%.")

    st.subheader("Status tiap bidang")
    st.dataframe(hasil)
    if len(wedge_k):
        st.subheader("Pasangan bidang wedge kritis")
        st.dataframe(wedge_k)

# --- Tab 5: interpretasi & ekspor ---
with tab5:
    st.subheader("Interpretasi geologi")
    for baris_teks in interpretasi(hasil, wedge_k, lereng_dip, phi):
        st.markdown(baris_teks)
    st.subheader("Ekspor hasil")
    e1, e2, e3 = st.columns(3)
    e1.download_button("⬇️ Hasil analisis (CSV)",
                       hasil.to_csv(index=False).encode("utf-8"), "hasil_stereoslope.csv")
    e2.download_button("⬇️ Wedge kritis (CSV)",
                       wedge_k.to_csv(index=False).encode("utf-8"), "wedge_kritis.csv")
    e3.download_button("⬇️ Gambar stereonet (PNG)", png.getvalue(), "stereonet.png",
                       mime="image/png")