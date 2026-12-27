"""Dasbor ARIMA intervensi harga saham bulanan, dengan opsi memasukkan data baru."""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, lilliefors
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore")
st.set_page_config(page_title="ARIMA intervensi harga saham", page_icon="📉", layout="wide")

# ---------- Palet warna kalem & kontras tinggi ----------
BIRU   = "#1d4ed8"
BIRU_M = "#2563eb"
ORANYE = "#d97706"
ABU    = "#64748b"
TEAL   = "#0f766e"
HIJAU  = "#15803d"
MERAH  = "#b91c1c"
UNGU   = "#6d28d9"
TEXT   = "#0f172a"
MUTED  = "#475569"

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
ORDO = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]
CUTOFF_UJI = ["2023-12", "2024-06", "2024-12", "2025-06"]
MIN_PRA = 24

WARNA_PERIODE = {"Pra-pandemi": TEAL, "Pandemi": MERAH, "Pascapandemi": HIJAU}

# ---------- CSS: tema terang konsisten + proteksi kontras ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }

    /* Latar utama terang */
    .stApp { background-color: #f4f6f9 !important; }

    /* Bar atas Streamlit ikut terang */
    header[data-testid="stHeader"] {
        background: #f4f6f9 !important;
        background-color: #f4f6f9 !important;
    }
    header[data-testid="stHeader"] * { color: #1e293b !important; }
    header[data-testid="stHeader"] svg { fill: #1e293b !important; }

    /* Sidebar terang */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #cbd5e1 !important;
    }

    /* Teks umum terbaca gelap */
    .stApp p, .stApp span, .stApp label, .stApp li { color: #1e293b !important; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div { color: #1e293b !important; }

    /* Proteksi khusus banner: semua elemen di dalamnya WAJIB putih */
    .stApp .hero-banner,
    .stApp .hero-banner * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stApp .hero-banner .hero-sub,
    .stApp .hero-banner .hero-sub * {
        color: #dbeafe !important;
        -webkit-text-fill-color: #dbeafe !important;
    }

    /* Subjudul tab */
    [data-testid="stMarkdownContainer"] h3 {
        color: #1e3a8a !important;
        font-weight: 700;
        margin-top: 10px;
        border-left: 4px solid #2563eb;
        padding-left: 10px;
    }
    [data-testid="stMarkdownContainer"] h2 {
        color: #0f172a !important;
    }

    /* Selectbox / dropdown dipaksa terang */
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #0f172a !important;
    }
    div[data-baseweb="select"] svg { fill: #334155 !important; }

    div[data-baseweb="popover"] ul,
    div[data-baseweb="popover"] li {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    div[data-baseweb="popover"] li:hover { background-color: #eff6ff !important; }

    /* Radio & checkbox */
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label p { color: #1e293b !important; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 2px solid #cbd5e1;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff !important;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        border: 1px solid #cbd5e1;
        border-bottom: none;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab"] p { color: #334155 !important; font-weight: 600; }
    .stTabs [aria-selected="true"] {
        background: #eff6ff !important;
        border-color: #2563eb !important;
        border-bottom: 3px solid #2563eb !important;
    }
    .stTabs [aria-selected="true"] p { color: #1d4ed8 !important; font-weight: 700; }

    /* Tombol unduh */
    .stDownloadButton button {
        background: #1d4ed8 !important;
        color: #ffffff !important;
        border: none;
        font-weight: 600;
        border-radius: 8px;
    }
    .stDownloadButton button p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .stDownloadButton button:hover { background: #1e40af !important; }

    /* Dataframe, expander, alert */
    [data-testid="stDataFrame"] {
        border-radius: 8px;
        border: 1px solid #cbd5e1;
        background: #ffffff !important;
    }
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary {
        background: #ffffff !important;
        color: #0f172a !important;
        border-color: #cbd5e1 !important;
    }
    [data-testid="stExpander"] summary p { color: #0f172a !important; font-weight: 600; }
    div[data-testid="stAlert"] * { color: #0f172a !important; }
    div[data-testid="stAlert"] {
        background-color: #eff6ff !important;
        border: 1px solid #bfdbfe !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------- Format angka Indonesia ----------
def angka(v, d=0):
    if v is None or pd.isna(v):
        return "–"
    s = f"{abs(v):,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return ("−" if v < 0 else "") + s


def rp(v):
    return "–" if v is None or pd.isna(v) else ("−" if v < 0 else "") + "Rp" + angka(abs(v))


def pval(v):
    return "–" if v is None or pd.isna(v) else "< 0,001" if v < 0.001 else angka(v, 3)


def nama_bulan(d):
    return f"{BULAN[d.month - 1]} {d.year}"


def kapital(teks):
    return teks[0].upper() + teks[1:] if teks else teks


# ---------- Komponen UI ----------
def kartu(col, judul, nilai, sub, warna, kosong=False):
    border = "#cbd5e1" if kosong else warna
    ncolor = "#94a3b8" if kosong else TEXT
    bg = "#f8fafc" if kosong else "#ffffff"
    col.markdown(f"""
    <div style="background:{bg}; border:1px solid #e2e8f0; border-top:4px solid {border};
                border-radius:10px; padding:14px 16px; height:100%;
                box-shadow:0 1px 3px rgba(15,23,42,0.05);">
        <div style="font-size:.70rem; color:{MUTED}; font-weight:700; text-transform:uppercase;
                    letter-spacing:.4px; line-height:1.3;">{judul}</div>
        <div style="font-size:1.45rem; font-weight:800; margin:6px 0; color:{ncolor};">{nilai}</div>
        <div style="font-size:.78rem; color:{MUTED}; line-height:1.35;">{sub}</div>
    </div>""", unsafe_allow_html=True)


def info_box(html, warna=BIRU_M, ikon="ℹ️"):
    st.markdown(f"""
    <div style="background:#ffffff; border:1px solid #e2e8f0; border-left:4px solid {warna};
                border-radius:8px; padding:11px 15px; margin:10px 0;
                color:#1e293b; font-size:.92rem; line-height:1.5;">
        <span style="margin-right:6px;">{ikon}</span>{html}
    </div>""", unsafe_allow_html=True)


# ---------- Membaca dan membersihkan data ----------
class DataTidakCocok(ValueError):
    """Masalah pada data yang bisa dijelaskan ke pengguna."""


def baca_angka(kolom):
    if pd.api.types.is_numeric_dtype(kolom):
        return kolom.astype(float)
    t = kolom.astype(str).str.replace(r"(?i)rp|idr|\s", "", regex=True)
    ada = t[t.str.fullmatch(r"-?\d[\d.,]*")]
    if (ada.str.contains(",", regex=False) & ada.str.contains(".", regex=False)).any():
        contoh = ada[ada.str.contains(",", regex=False) & ada.str.contains(".", regex=False)].iloc[0]
        desimal = "," if contoh.rfind(",") > contoh.rfind(".") else "."
    elif ada.str.contains(".", regex=False).any():
        desimal = "," if ada.str.fullmatch(r"-?\d{1,3}(\.\d{3})*").all() else "."
    else:
        desimal = "." if ada.str.fullmatch(r"-?\d{1,3}(,\d{3})*").all() else ","
    ribuan = "." if desimal == "," else ","
    return pd.to_numeric(t.str.replace(ribuan, "", regex=False).str.replace(desimal, ".", regex=False), errors="coerce")


def baca_tanggal(kolom):
    if pd.api.types.is_datetime64_any_dtype(kolom):
        return kolom
    t = kolom.astype(str).str.strip()
    if t.str.match(r"\d{4}-\d{1,2}").mean() > 0.5:
        return pd.to_datetime(t, errors="coerce", format="mixed")
    cara = [pd.to_datetime(t, errors="coerce", format="mixed", dayfirst=f) for f in (True, False)]
    return max(cara, key=lambda d: d.dt.to_period("M").nunique())


def cari_kolom(df, pola):
    for p in pola:
        for k in df.columns:
            if re.fullmatch(p, str(k).strip().lower()):
                return k
    return None


@st.cache_data(max_entries=20)
def baca_berkas(isi, nama):
    from io import BytesIO, StringIO
    if nama.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(isi))
    try:
        teks = isi.decode("utf-8-sig")
    except UnicodeDecodeError:
        teks = isi.decode("latin-1")
    return pd.read_csv(StringIO(teks), sep=None, engine="python", dtype=str)


def bersihkan(mentah):
    catatan = []
    kt = cari_kolom(mentah, ["date", "tanggal", "bulan", "month", "periode"])
    kc = cari_kolom(mentah, ["close", "close\\*", "penutupan", "harga penutupan", "terakhir", "harga", "price"])
    if kt is None or kc is None:
        raise DataTidakCocok("Berkas harus punya kolom tanggal (Date/Tanggal) dan harga penutupan (Close/Penutupan). "
                             f"Kolom yang ditemukan: {', '.join(map(str, mentah.columns))}.")
    df = pd.DataFrame({"Date": baca_tanggal(mentah[kt]), "Close": baca_angka(mentah[kc])})
    ka = cari_kolom(mentah, ["adj close", "adj close\\*\\*", "adj. close"])
    df["Adj"] = baca_angka(mentah[ka]) if ka is not None else np.nan
    buang = int((df.Date.isna() | df.Close.isna()).sum())
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    if buang:
        catatan.append(f"{buang} baris tanpa tanggal atau harga dilewati.")
    for i in df.index[df.Close <= 0]:
        dekat = df.Close[(df.index >= i - 2) & (df.index <= i + 2) & (df.Close > 0)]
        if len(dekat) and df.Adj[i] > 0 and abs(df.Adj[i] / dekat.mean() - 1) < 0.3:
            df.loc[i, "Close"] = df.Adj[i]
            catatan.append(f"Close {nama_bulan(df.Date[i])} bernilai 0 dan diganti dengan Adj Close ({rp(df.Adj[i])}).")
        else:
            raise DataTidakCocok(f"Harga {nama_bulan(df.Date[i])} bernilai 0 atau negatif. Perbaiki dulu di berkasnya.")
    if df.empty:
        raise DataTidakCocok("Tidak ada baris yang bisa dibaca.")
    bulan = df.Date.dt.to_period("M")
    if bulan.duplicated().any():
        catatan.append("Ada beberapa baris dalam satu bulan, jadi dipakai harga terakhir tiap bulan.")
    df = df.assign(P=bulan).groupby("P").Close.last()
    hilang = pd.period_range(df.index[0], df.index[-1], freq="M").difference(df.index)
    if len(hilang):
        raise DataTidakCocok("Data bulanan tidak lengkap. Bulan yang belum ada: "
                             + ", ".join(nama_bulan(p) for p in hilang[:12]) + (" dan lainnya." if len(hilang) > 12 else "."))
    loncat = df.pct_change().abs()
    for p in loncat.index[loncat > 0.6]:
        catatan.append(f"Harga {nama_bulan(p)} berubah lebih dari 60% dalam sebulan. Cek salah ketik atau stock split.")
    return pd.DataFrame({"Date": df.index.to_timestamp(), "Close": df.to_numpy(float)}), catatan


@st.cache_data
def data_bawaan():
    return pd.read_csv(Path(__file__).parent / "INDF_bersih.csv", parse_dates=["Date"]).astype({"Close": float})


# ---------- Model ----------
def fit(y, X=None, ordo=(0, 1, 0)):
    return ARIMA(y, exog=X, order=ordo, trend="n").fit()


def akurasi(aktual, ramal):
    e = aktual - ramal
    return {"MAE": np.mean(abs(e)), "RMSE": np.sqrt(np.mean(e**2)), "MAPE": 100 * np.mean(abs(e) / aktual)}


def susun(kandidat, n):
    t = np.arange(1, n + 1)
    return np.column_stack([(t >= w) if j == "Step" else (t == w) for j, w in kandidat]).astype(float)


def daftar_kandidat(ts, tp):
    return [(), (("Step", ts),), (("Pulse", ts),), (("Step", tp),), (("Step", ts), ("Step", tp)), (("Step", ts), ("Pulse", tp))]


@st.cache_data(max_entries=200, show_spinner="Mengestimasi model…")
def bandingkan(y, nc, ts, tp, ordo):
    yin, dasar, baris = y[:nc], fit(y[:nc], ordo=ordo), []
    for k in daftar_kandidat(ts, tp):
        koef, p, lr, plr, m = [np.nan] * 2, [np.nan] * 2, np.nan, np.nan, dasar
        if k:
            X = susun(k, len(y))[:nc]
            m = fit(yin, X, ordo)
            if ordo == (0, 1, 0):
                o = sm.OLS(np.diff(yin), np.diff(X, axis=0)).fit()
                b, pb = list(o.params), list(o.pvalues)
            else:
                b, pb = list(m.params[: len(k)]), list(m.pvalues[: len(k)])
            koef, p = (b + [np.nan])[:2], (pb + [np.nan])[:2]
            lr = 2 * (m.llf - dasar.llf)
            plr = stats.chi2.sf(lr, len(k))
        lag = min(24, (nc - 1) // 3)
        baris.append(dict(w0=koef[0], p0=p[0], w1=koef[1], p1=p[1], AIC=m.aic, BIC=m.bic, sigma2=m.params[-1], LR=lr, pLR=plr,
                          LB=acorr_ljungbox(m.resid[1:], lags=[lag]).lb_pvalue.iloc[0]))
    return pd.DataFrame(baris)


@st.cache_data(max_entries=200)
def ramalkan(y, nc, kandidat, ordo):
    n = len(y)
    X = susun(kandidat, n) if kandidat else None
    m, dasar = fit(y[:nc], None if X is None else X[:nc], ordo), fit(y[:nc], ordo=ordo)
    f = m.get_forecast(n - nc, exog=None if X is None else X[nc:])
    sk, skd = f.conf_int(alpha=0.05), dasar.get_forecast(n - nc).conf_int(alpha=0.05)
    satu = m.apply(y, exog=X, refit=False).get_prediction(start=nc, end=n - 1).predicted_mean
    r = pd.DataFrame({"Statis": f.predicted_mean, "Rolling": satu, "Bawah": sk[:, 0], "Atas": sk[:, 1],
                      "BawahDasar": skd[:, 0], "AtasDasar": skd[:, 1]})
    return r, m.resid[1:], akurasi(y[nc:], r.Statis.values), akurasi(y[nc:], r.Rolling.values)


@st.cache_data(max_entries=50)
def model_dasar(pra):
    uji, ordo = [], []
    for nama, v in [("Level", pra), ("Differencing 1", np.diff(pra))]:
        a, k = adfuller(v, autolag="AIC"), kpss(v, nlags="auto")
        uji.append({"Data": nama, "ADF": angka(a[0], 3), "p ADF": pval(a[1]), "KPSS": angka(k[0], 3),
                    "p KPSS": "> 0,100" if k[1] >= 0.1 else "< 0,010" if k[1] <= 0.01 else pval(k[1])})
    for o in ORDO:
        m = fit(pra, ordo=o)
        lag = min(12, (len(pra) - 1) // 3)
        ordo.append(dict(o=o, AIC=m.aic, BIC=m.bic, sigma=float(np.sqrt(m.params[-1])),
                         par="; ".join(f"{a} = {angka(b, 3)} (p = {pval(c)})" for a, b, c in zip(m.param_names, m.params, m.pvalues) if a != "sigma2") or "–",
                         LB=acorr_ljungbox(m.resid[1:], lags=[lag]).lb_pvalue.iloc[0]))
    return pd.DataFrame(uji), pd.DataFrame(ordo)


# ---------- Tema chart ----------
def tata(fig, tinggi=380, y=None):
    fig.update_layout(
        template="plotly_white",
        height=tinggi,
        margin=dict(l=10, r=10, t=44, b=10),
        hovermode="x unified",
        separators=",.",
        legend=dict(orientation="h", y=1.14, x=0,
                    font=dict(color=TEXT, size=11),
                    bgcolor="rgba(255,255,255,0.9)"),
        yaxis_title=y,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=12),
        hoverlabel=dict(bgcolor="#ffffff", font_size=12, font_family="Inter",
                        font_color=TEXT, bordercolor="#cbd5e1"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1",
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#e2e8f0", zerolinecolor="#94a3b8",
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED))
    if y == "Rupiah":
        fig.update_yaxes(tickformat=",.0f")
    return fig


def tampil(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def nama_ordo(o):
    return f"ARIMA({o[0]},{o[1]},{o[2]})"


# ---------- Sidebar: sumber data ----------
SUMBER = ["Data INDF bawaan", "Tambah bulan baru INDF", "Unggah berkas"]
saham, catatan = "INDF.JK", []
with st.sidebar:
    st.header("Data")
    sumber = st.radio("Sumber data", SUMBER)
    data = data_bawaan()
    if sumber == SUMBER[1]:
        st.caption("Isi harga penutupan akhir bulan. Baris bisa ditambah di bawah tabel.")
        berikut = data.Date.iloc[-1] + pd.offsets.MonthBegin(1)
        awal = pd.DataFrame({"Date": [berikut], "Close": pd.Series([None], dtype="float")})
        isian = st.data_editor(awal, num_rows="dynamic", hide_index=True, width="stretch", key="tambah", column_config={
            "Date": st.column_config.DateColumn("Bulan", format="MM/YYYY"),
            "Close": st.column_config.NumberColumn("Close (Rp)", min_value=1, format="%d")})
        isian = isian.dropna()
        if len(isian):
            baru = isian.assign(Date=pd.to_datetime(isian.Date).dt.to_period("M").dt.to_timestamp())
            data = pd.concat([data, baru]).drop_duplicates("Date", keep="last")
            catatan.append(f"{len(baru)} bulan dimasukkan manual.")
    elif sumber == SUMBER[2]:
        st.caption("CSV atau Excel dengan kolom Date dan Close, seperti hasil unduhan Yahoo Finance.")
        st.download_button("Unduh contoh format", data.tail(24).to_csv(index=False, date_format="%Y-%m-%d"),
                           "contoh_format.csv", "text/csv")
        berkas = st.file_uploader("Berkas data", type=["csv", "xlsx"])
        saham = st.text_input("Nama saham", "INDF.JK").strip() or "Saham"
        if berkas is None:
            st.info("Belum ada berkas — menampilkan data INDF bawaan.")
            saham = "INDF.JK"
        else:
            data = None

galat = None
try:
    if data is None:
        data = baca_berkas(berkas.getvalue(), berkas.name)
    if sumber != SUMBER[0]:
        data, c = bersihkan(data)
        catatan += c
        kini = pd.Timestamp.now(tz="Asia/Jakarta").strftime("%Y-%m")
        if data.Date.iloc[-1].strftime("%Y-%m") >= kini:
            with st.sidebar:
                if st.checkbox("Keluarkan bulan yang belum selesai", True,
                               help="Harga bulan berjalan belum harga penutupan akhir bulan."):
                    catatan.append(f"{nama_bulan(data.Date.iloc[-1])} dikeluarkan karena bulannya belum selesai.")
                    data = data[data.Date.dt.strftime("%Y-%m") < kini].reset_index(drop=True)
except Exception as e:
    galat = str(e) if isinstance(e, DataTidakCocok) else \
        "Berkas tidak bisa dibaca. Pastikan formatnya CSV atau Excel dan tidak rusak."

if galat:
    st.error(galat)
    st.stop()

df = data.copy()
y, n = df.Close.to_numpy(float), len(df)
df["Label"] = df.Date.map(nama_bulan)
df["Selisih"], df["Persen"] = df.Close.diff(), 100 * df.Close.pct_change()
label = df.Label.tolist()
kode = df.Date.dt.strftime("%Y-%m").tolist()
if n < MIN_PRA + 12:
    st.error(f"Data hanya berisi {n} bulan. Model butuh minimal {MIN_PRA + 12} bulan.")
    st.stop()


def cari(bulan):
    return kode.index(bulan) + 1 if bulan in kode else None


# ---------- Header profesional (div, bukan h1 agar tidak tertimpa CSS global) ----------
st.markdown(f"""
<div class="hero-banner" style="background: linear-gradient(135deg, #0f2942 0%, #1e40af 100%);
            padding: 20px 26px; border-radius: 12px; margin-bottom: 14px;">
    <div class="hero-sub" style="font-size: .76rem; font-weight: 700; letter-spacing: 1.5px;">
        ANALISIS DERET WAKTU · ARIMA INTERVENSI
    </div>
    <div style="font-size: 1.75rem; font-weight: 800; margin: 6px 0 4px 0; line-height: 1.25;">
        Dampak COVID-19 pada Harga Saham {saham}
    </div>
    <div class="hero-sub" style="font-size: .90rem;">
        {n} harga penutupan bulanan &nbsp;·&nbsp; {label[0]} sampai {label[-1]}
    </div>
</div>
""", unsafe_allow_html=True)

if catatan:
    st.info("Catatan data: " + " · ".join(catatan))
if sumber != SUMBER[0]:
    st.download_button("Unduh data bersih",
                       df[["Date", "Close"]].to_csv(index=False, date_format="%Y-%m-%d"),
                       "INDF_bersih.csv", "text/csv",
                       help="Data yang dimasukkan di sini hilang saat halaman ditutup. "
                            "Untuk menyimpannya, ganti INDF_bersih.csv di GitHub dengan berkas ini.")


# ---------- Sidebar: pengaturan model ----------
with st.sidebar:
    st.header("Pengaturan Model")
    id_ = f"{sumber}-{kode[0]}-{kode[-1]}"
    calon = list(range(MIN_PRA + 1, n - 5))

    def pilih_bulan(teks, opsi, bawaan, kunci, bantuan=None):
        return st.selectbox(teks, opsi, index=opsi.index(bawaan) if bawaan in opsi else None,
                            format_func=lambda i: label[i - 1],
                            placeholder="Pilih bulan", key=f"{kunci}-{id_}", help=bantuan)

    with st.expander("Waktu intervensi", expanded=cari("2020-02") not in calon):
        ts = pilih_bulan("Awal penurunan permanen (Step)", calon, cari("2020-02"), "step",
                         "Bulan ketika harga turun dan bertahan rendah setelahnya.")
        tp = pilih_bulan("Guncangan sesaat (Pulse)", [i for i in calon if i != ts], cari("2020-05"), "pulse",
                         "Bulan ketika harga turun tajam lalu pulih sebulan kemudian.")
        akhir = pilih_bulan("Akhir masa pandemi", [i for i in range(1, n) if ts and i > ts], cari("2022-12"), "akhir")

if not (ts and tp and akhir):
    st.warning("Pilih ketiga bulan di bagian **Waktu intervensi** pada sidebar untuk mulai mengestimasi model.")
    st.stop()

uji_pra, ordo_pra = model_dasar(y[: ts - 1])
ordo_aic = ordo_pra.o[ordo_pra.AIC.idxmin()]
with st.sidebar:
    opsi = list(range(max(ts, tp) + 2, n))
    bawaan = cari("2024-12") if cari("2024-12") in opsi else \
        opsi[min(len(opsi) - 1, max(0, round(0.84 * n) - opsi[0]))]
    nc = pilih_bulan("Batas data latih (in-sample)", opsi, bawaan, "cutoff",
                     "Bulan terakhir yang dipakai untuk melatih model; sisanya untuk menguji ramalan.")
    ordo = st.selectbox("Model dasar ARIMA", ORDO, format_func=nama_ordo, key=f"ordo-{id_}",
                        help="Bandingkan kandidatnya di tab Model dasar.")
if nc is None:
    st.stop()

kandidat = daftar_kandidat(ts, tp)
nama = [" + ".join(f"{j} {label[w - 1]}" for j, w in k) or "Dasar, tanpa intervensi" for k in kandidat]
model = bandingkan(y, nc, ts, tp, ordo)
with st.sidebar:
    pakai = st.selectbox("Model untuk ramalan", range(len(nama)), index=int(model.AIC.idxmin()),
                         format_func=lambda i: nama[i],
                         key=f"pakai-{id_}-{ts}-{tp}-{nc}-{ordo}",
                         help="Awalnya dipilih model dengan AIC terkecil (paling sesuai data).")
    st.caption(f"Data latih: {nc} bulan · Data uji: {n - nc} bulan")
    st.divider()
    st.caption("Milla Adeliya · Statistika ITS")

t = np.arange(1, n + 1)
df["Periode"] = np.where(t < ts, "Pra-pandemi", np.where(t <= akhir, "Pandemi", "Pascapandemi"))
sigma = float(ordo_pra.sigma[ORDO.index((0, 1, 0))])
ramal, resid, ak_s, ak_r = ramalkan(y, nc, kandidat[pakai], ordo)
best = model.iloc[pakai]


# ---------- Ringkasan sederhana ----------
def label_akurasi(mape):
    if mape < 5:   return "sangat akurat"
    if mape < 10:  return "akurat"
    if mape < 20:  return "cukup akurat"
    return "kurang akurat (perlu hati-hati)"


poin_int = []
for i in range(len(kandidat[pakai])):
    j, w = kandidat[pakai][i]
    nilai, p = best[f"w{i}"], best[f"p{i}"]
    jenis = "Penurunan permanen (step)" if j == "Step" else "Guncangan sesaat (pulse)"
    persen = 100 * nilai / y[w - 2]
    sig = "signifikan secara statistik" if (not pd.isna(p) and p < 0.05) else "belum cukup bukti (tidak signifikan)"
    poin_int.append(f"• {jenis} pada {label[w-1]}: sekitar <b>{rp(nilai)}</b> ({angka(persen,1)}% dari bulan sebelumnya), {sig}.")

if not poin_int:
    poin_int.append("• Model terpilih tidak memakai variabel intervensi (hanya pola dasar ARIMA).")
poin_int.append(f"• Tingkat akurasi ramalan keluar-sampel: <b>{angka(ak_s['MAPE'], 2)}%</b> ({label_akurasi(ak_s['MAPE'])}).")

st.markdown(f"""
<div style="background:#ffffff; border:1px solid #cbd5e1; border-left:5px solid #1d4ed8;
            border-radius:10px; padding:14px 18px; margin:12px 0;">
    <div style="font-size:.82rem; font-weight:800; color:#1e3a8a; letter-spacing:.5px; margin-bottom:8px;">
        RINGKASAN SINGKAT (BAHASA SEDERHANA)
    </div>
    <div style="font-size:.93rem; color:#1e293b; line-height:1.65;">
        {'<br>'.join(poin_int)}
    </div>
</div>
""", unsafe_allow_html=True)

if ordo != ordo_aic:
    info_box(f"Catatan teknis: pada data pra-pandemi, model dengan AIC terkecil adalah "
             f"<b>{nama_ordo(ordo_aic)}</b>, sedangkan yang dipakai <b>{nama_ordo(ordo)}</b>. "
             f"Lihat tab <b>Model dasar</b>.", ORANYE, "⚠️")

# ---------- Kartu metrik ----------
k = st.columns(4)
warna_int = [ORANYE, UNGU]
for i in range(2):
    if i < len(kandidat[pakai]):
        j, w = kandidat[pakai][i]
        nilai, p = best[f"w{i}"], best[f"p{i}"]
        judul = f"{'Step' if j == 'Step' else 'Pulse'} · {label[w - 1]}"
        sub = f"{angka(100 * nilai / y[w - 2], 1)}% dari {label[w - 2]} · p = {pval(p)}" \
              + ("" if p < 0.05 else " · tidak signifikan")
        kartu(k[i], judul, rp(nilai), sub, warna_int[i])
    else:
        kartu(k[i], f"Intervensi {i + 1}", "–", "Tidak ada di model ini", ABU, kosong=True)
kartu(k[2], "MAPE ramalan statis", angka(ak_s["MAPE"], 2) + "%",
      f"MAE {rp(ak_s['MAE'])} · RMSE {rp(ak_s['RMSE'])}", BIRU_M)
kartu(k[3], "MAPE satu langkah ke depan", angka(ak_r["MAPE"], 2) + "%",
      f"MAE {rp(ak_r['MAE'])} · RMSE {rp(ak_r['RMSE'])}", TEAL)

st.write("")
tab1, tab0, tab2, tab3, tab4 = st.tabs([
    "Pergerakan harga", "Model dasar", "Model intervensi", "Ramalan", "Sensitivitas"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("Harga penutupan bulanan")
    st.caption("Garis biru adalah harga tiap bulan. Latar berwarna menandai periode pra-pandemi, pandemi, dan pascapandemi; garis putus-putus adalah rata-rata periode.")
    fig = go.Figure()
    for nama_p, g in df.groupby("Periode", sort=False):
        fig.add_vrect(x0=g.Date.iloc[0], x1=g.Date.iloc[-1],
                      fillcolor=WARNA_PERIODE[nama_p], opacity=0.045, line_width=0)
    fig.add_vrect(x0=df.Date[ts - 1], x1=df.Date[akhir - 1],
                  fillcolor=MERAH, opacity=0.08, line_width=0,
                  annotation_text="Masa pandemi", annotation_position="top left",
                  annotation_font_color=MERAH, annotation_font_size=11)
    fig.add_scatter(x=df.Date, y=df.Close, name="Harga penutupan",
                    line=dict(color=BIRU, width=2.4),
                    customdata=df.Label,
                    hovertemplate="%{customdata}: <b>Rp%{y:,.0f}</b><extra></extra>")
    for nama_p, g in df.groupby("Periode", sort=False):
        fig.add_scatter(x=[g.Date.iloc[0], g.Date.iloc[-1]], y=[g.Close.mean()] * 2,
                        mode="lines", hoverinfo="skip",
                        name=f"Rata-rata {nama_p}", legendgroup=f"avg-{nama_p}",
                        line=dict(color=WARNA_PERIODE[nama_p], width=1.6, dash="dash"))
    tampil(tata(fig, 400, "Rupiah"))

    a, b = st.columns(2)
    with a:
        st.subheader("Perubahan harga awal pandemi")
        st.caption("Batang menunjukkan selisih rupiah antar bulan. Batang oranye melewati 2σ, merah melewati 3σ.")
        d = df.iloc[ts - 1 : ts + 13]
        warna_bar = []
        for v in d.Selisih:
            if pd.isna(v):              warna_bar.append(BIRU_M)
            elif abs(v) > 3 * sigma:    warna_bar.append(MERAH)
            elif abs(v) > 2 * sigma:    warna_bar.append(ORANYE)
            else:                       warna_bar.append(BIRU_M)
        fig = go.Figure(go.Bar(x=d.Label, y=d.Selisih, marker_color=warna_bar,
                               customdata=d.Persen,
                               hovertemplate="Rp%{y:,.0f} (%{customdata:.1f}%)<extra></extra>"))
        for kali, gaya, wg in [(2, "dot", ORANYE), (3, "dash", MERAH)]:
            for s in (1, -1):
                fig.add_hline(y=s * kali * sigma, line=dict(color=wg, width=1.3, dash=gaya),
                              annotation_text=f"{'+' if s > 0 else '−'}{kali}σ",
                              annotation_position="top right",
                              annotation_font_color=wg, annotation_font_size=10)
        tampil(tata(fig, 340, "Rupiah"))
        st.caption(f"σ pra-pandemi = Rp{angka(sigma, 1)}.")
    with b:
        st.subheader("Statistik per periode")
        g = df.groupby("Periode", sort=False).Close
        s = pd.DataFrame({"Bulan": g.size().map(angka), "Rata-rata": g.mean().map(rp),
                          "Median": g.median().map(rp), "Min": g.min().map(rp),
                          "Maks": g.max().map(rp),
                          "CV": (100 * g.std() / g.mean()).map(lambda v: angka(v, 1) + "%")})
        st.dataframe(s, width="stretch")

# ================= TAB 0 =================
with tab0:
    st.subheader("Stasioneritas data pra-intervensi")
    st.caption("ADF: p < 0,05 berarti data stasioner (tidak punya tren). KPSS: p > 0,05 berarti stasioner.")
    st.dataframe(uji_pra, hide_index=True, width="stretch")

    st.subheader("Kandidat model ARIMA")
    st.caption("AIC/BIC lebih kecil = model lebih baik. Ljung–Box p > 0,05 berarti sisaan sudah acak/bersih.")
    st.dataframe(pd.DataFrame({
        "Model": ordo_pra.o.map(nama_ordo),
        "Parameter": ordo_pra.par,
        "AIC": ordo_pra.AIC.map(lambda v: angka(v, 2)),
        "BIC": ordo_pra.BIC.map(lambda v: angka(v, 2)),
        "p Ljung–Box": ordo_pra.LB.map(pval),
    }), hide_index=True, width="stretch")
    info_box(f"AIC terkecil dimiliki <b>{nama_ordo(ordo_aic)}</b>. "
             f"Model dasar yang sedang dipakai adalah <b>{nama_ordo(ordo)}</b>.", BIRU_M, "🏆")

# ================= TAB 2 =================
with tab2:
    st.subheader("Perbandingan model")
    st.caption("Setiap baris adalah kombinasi intervensi. ω₀/ω₁ adalah perkiraan dampak dalam rupiah; p < 0,05 berarti dampak nyata secara statistik.")
    t = model.set_axis(pd.Index(nama, name="Model"))
    st.dataframe(pd.DataFrame({
        "ω₀ (Rp)": t.w0.map(lambda v: angka(v, 1)), "p ω₀": t.p0.map(pval),
        "ω₁ (Rp)": t.w1.map(lambda v: angka(v, 1)), "p ω₁": t.p1.map(pval),
        "AIC": t.AIC.map(lambda v: angka(v, 2)), "BIC": t.BIC.map(lambda v: angka(v, 2)),
        "LR": t.LR.map(lambda v: angka(v, 2)), "p LR": t.pLR.map(pval),
        "p Ljung–Box": t.LB.map(pval),
    }), width="stretch")
    turun = 100 * (1 - best.sigma2 / t.sigma2.iloc[0])
    info_box(f"AIC terkecil dimiliki <b>{t.AIC.idxmin()}</b>. "
             f"Model yang dipakai mengubah varians residual "
             f"<b>{angka(-turun, 1)}%</b> dibandingkan model dasar.", UNGU, "🏆")

    a, b = st.columns(2)
    with a:
        st.subheader("ACF residual")
        st.caption("Batang yang melewati garis putus-putus merah menandakan masih ada pola tersisa.")
        nlag = min(24, len(resid) // 2)
        batas = 1.96 / np.sqrt(len(resid))
        fig = go.Figure(go.Bar(x=list(range(1, nlag + 1)),
                               y=acf(resid, nlags=nlag, fft=False)[1:],
                               marker_color=TEAL,
                               hovertemplate="lag %{x}: %{y:.3f}<extra></extra>"))
        for s in (1, -1):
            fig.add_hline(y=s * batas, line=dict(color=MERAH, width=1.3, dash="dash"))
        fig.update_xaxes(title="Lag")
        fig.update_yaxes(range=[-0.4, 0.4])
        tampil(tata(fig, 340, "Autokorelasi"))
    with b:
        st.subheader("Uji residual")
        st.caption("Asumsi model terpenuhi jika p > 0,05 (sisaan acak dan berdistribusi normal).")
        lb = acorr_ljungbox(resid, lags=[v for v in (6, 12, 18, 24) if v < len(resid)])
        uji = [(f"Ljung–Box lag {i}", r.lb_stat, r.lb_pvalue) for i, r in lb.iterrows()]
        uji += [("Jarque–Bera", *stats.jarque_bera(resid)[:2]),
                ("Shapiro–Wilk", *stats.shapiro(resid)[:2]),
                ("Lilliefors", *lilliefors(resid)[:2])]
        st.dataframe(pd.DataFrame([
            (u, angka(s, 3), pval(p), "Terpenuhi" if p > 0.05 else "Ditolak")
            for u, s, p in uji
        ], columns=["Uji", "Statistik", "p", "Asumsi"]), hide_index=True, width="stretch")

# ================= TAB 3 =================
with tab3:
    st.subheader("Ramalan dibandingkan harga aktual")
    st.caption("Garis biru = ramalan untuk seluruh periode uji; garis oranye putus-putus = ramalan satu bulan ke depan; area biru muda = rentang kepercayaan 95%.")
    out, lalu = df.iloc[nc:], df.iloc[max(0, nc - 36):]
    fig = go.Figure()
    fig.add_scatter(x=out.Date, y=ramal.Atas, line=dict(width=0),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=out.Date, y=ramal.Bawah, line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(37,99,235,0.14)",
                    hoverinfo="skip", name="Selang kepercayaan 95%")
    fig.add_scatter(x=lalu.Date, y=lalu.Close, name="Aktual",
                    line=dict(color=ABU, width=2.4), hovertemplate="Rp%{y:,.0f}")
    fig.add_scatter(x=out.Date, y=ramal.Statis, name="Ramalan statis",
                    line=dict(color=BIRU_M, width=2), hovertemplate="Rp%{y:,.0f}")
    fig.add_scatter(x=out.Date, y=ramal.Rolling, name="Satu langkah ke depan",
                    line=dict(color=ORANYE, width=2, dash="dot"),
                    hovertemplate="Rp%{y:,.0f}")
    tampil(tata(fig, 420, "Rupiah"))
    if ordo == (0, 1, 0):
        st.caption("Untuk model random walk ARIMA(0,1,0), ramalan statis berbentuk garis datar mengikuti harga terakhir data latih.")
    aktual = out.Close.to_numpy()
    dalam = int(((aktual >= ramal.Bawah) & (aktual <= ramal.Atas)).sum())
    sempit = 100 * (1 - ((ramal.Atas - ramal.Bawah) / (ramal.AtasDasar - ramal.BawahDasar)).mean())
    info_box(
        f"Selang kepercayaan 95% mencakup <b>{dalam} dari {len(out)}</b> harga aktual "
        f"dan rata-rata <b>{angka(abs(sempit), 1)}%</b> lebih "
        f"{'sempit' if sempit >= 0 else 'lebar'} daripada selang model dasar.",
        TEAL, "📏"
    )
    hasil = pd.DataFrame({"Bulan": out.Label.values, "Aktual": aktual,
                          "Statis": ramal.Statis.round(), "Satu langkah": ramal.Rolling,
                          "Batas bawah": ramal.Bawah.round(), "Batas atas": ramal.Atas.round()})
    with st.expander("Lihat tabel ramalan"):
        st.dataframe(hasil.set_index("Bulan").map(rp), width="stretch")
        st.download_button("Unduh CSV", hasil.to_csv(index=False).encode("utf-8-sig"),
                           "ramalan.csv", "text/csv")

# ================= TAB 4 =================
with tab4:
    st.subheader("Apakah hasil berubah jika batas data latih digeser?")
    st.caption("Tabel ini mengecek kestabilan kesimpulan saat pembagian data latih/uji diubah. ΔAIC negatif berarti model intervensi lebih baik dari model dasar.")
    baris = []
    for c in sorted({nc, *[v for v in map(cari, CUTOFF_UJI) if v in opsi]}):
        z = bandingkan(y, c, ts, tp, ordo)
        _, _, s_, r_ = ramalkan(y, c, kandidat[pakai], ordo)
        baris.append({"Cut-off": label[c - 1], "In/out-sample": f"{c}/{n - c}",
                      "ω₀ (Rp)": angka(z.w0[pakai]), "ω₁ (Rp)": angka(z.w1[pakai]),
                      "ΔAIC": angka(z.AIC[pakai] - z.AIC[0], 1),
                      "p Ljung–Box": pval(z.LB[pakai]),
                      "MAPE statis": angka(s_["MAPE"], 2) + "%",
                      "MAPE satu langkah": angka(r_["MAPE"], 2) + "%"})
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")
    st.caption(f"Model: {nama[pakai]}.")
