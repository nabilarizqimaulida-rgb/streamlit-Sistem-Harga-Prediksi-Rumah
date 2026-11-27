import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Sistem Prediksi Harga Rumah", page_icon="🏠", layout="wide")

FILE_DATA = "jabodetabek_house_price.csv"
COLS = ["price_in_rp", "city", "bedrooms", "bathrooms", "land_size_m2", "building_size_m2"]
NAMA = {
    "price_in_rp": "Harga", "city": "Kota", "bedrooms": "Kamar tidur",
    "bathrooms": "Kamar mandi", "land_size_m2": "Luas tanah (m²)",
    "building_size_m2": "Luas bangunan (m²)",
}

for kunci, nilai in {"riwayat": [], "gelap": False, "efek": True}.items():
    if kunci not in st.session_state:
        st.session_state[kunci] = nilai


def rupiah(angka):
    return "Rp " + f"{angka:,.0f}".replace(",", ".")


# ---------------- Data dan model ----------------
@st.cache_data
def muat_data(hapus_ekstrem):
    df = pd.read_csv(FILE_DATA)[COLS].dropna()
    if hapus_ekstrem:
        df = df[df["price_in_rp"] < df["price_in_rp"].quantile(0.99)]
    return df.reset_index(drop=True)


@st.cache_resource
def latih(hapus_ekstrem, nama, pohon, uji):
    df = muat_data(hapus_ekstrem)
    X = pd.get_dummies(df.drop(columns="price_in_rp"), columns=["city"])
    y = df["price_in_rp"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=uji / 100, random_state=42)
    if nama == "Random Forest":
        model = RandomForestRegressor(n_estimators=pohon, random_state=42, n_jobs=-1)
    else:
        model = LinearRegression()
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrik = {
        "r2": r2_score(y_te, pred),
        "mae": mean_absolute_error(y_te, pred),
        "rmse": mean_squared_error(y_te, pred) ** 0.5,
    }
    sampel = df.loc[y_te.index[:8]].copy()
    sampel["prediksi"] = pred[:8]
    return model, list(X.columns), metrik, sampel


# ---------------- Tema ----------------
TERANG = """
color-scheme: light;
--bg:#f3f5f9; --text:#1b2437; --muted:#4b5870; --card:#ffffff; --border:#c9d2e2;
--input:#ffffff; --pop:#ffffff; --hover:#e9eef8; --accent:#0b3d91; --btn:#0b3d91;
--hasil:#eaf1fd; --hasiltext:#0b2a66; --side:#eef2f9; --thbg:#0b3d91; --thtext:#ffffff;
--stripe:#f4f7fc; --top:#061a40; --banner:#0b3d91;
"""

GELAP = """
color-scheme: dark;
--bg:#0b1220; --text:#eef2fb; --muted:#b4bfd4; --card:#131c2e; --border:#33425f;
--input:#0f1729; --pop:#18223a; --hover:#1f2d4d; --accent:#8fbcff; --btn:#2563eb;
--hasil:#172a4d; --hasiltext:#f0f5ff; --side:#0a101d; --thbg:#1f3157; --thtext:#eef2fb;
--stripe:#16213a; --top:#050a14; --banner:#12254f;
"""

st.markdown(f"<style>:root{{{GELAP if st.session_state.gelap else TERANG}}}</style>",
            unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Merriweather:wght@400;700;900&family=Source+Sans+3:wght@400;600;700&display=swap');

footer {display:none !important;}
header[data-testid="stHeader"] {background: transparent !important;}
.stApp {background: var(--bg) !important;}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background: transparent !important;}
.block-container {padding-top:52px; max-width:1200px;}
section[data-testid="stSidebar"] {background: var(--side) !important; border-right:1px solid var(--border);}
section[data-testid="stSidebar"] > div {background: transparent !important;}

/* ===== FONT ===== */
.stApp, .stApp div, .stApp p, .stApp label, .stApp li, .stApp input,
.stApp button, .stApp table, .stApp td, .stApp th {
    font-family: 'Source Sans 3','Segoe UI',Arial,sans-serif !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp .b-judul, .stApp .seksi, .stApp .sec-t,
.stApp .ph-t, .stApp .kartu-v, .stApp .hasil .nilai {
    font-family: 'Merriweather',Georgia,'Times New Roman',serif !important;}

/* ===== SEMUA TEKS MENGIKUTI TEMA (gelap maupun terang) ===== */
.stApp, .stApp *,
[data-baseweb="popover"] *, [data-baseweb="menu"] *, [data-baseweb="tooltip"] *,
[data-testid="stTooltipContent"] *, [data-testid="stSidebar"] *,
header[data-testid="stHeader"] * {color: var(--text) !important;}

/* ===== KOTAK ISIAN (pilihan kota, angka, dll): semua lapisan ikut tema ===== */
.stApp [data-baseweb="input"], .stApp [data-baseweb="input"] *,
.stApp [data-baseweb="base-input"], .stApp [data-baseweb="base-input"] *,
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="select"] > div *,
.stApp [data-baseweb="textarea"], .stApp [data-baseweb="textarea"] *,
.stApp input, .stApp textarea {
    background: var(--input) !important; background-color: var(--input) !important;
    color: var(--text) !important; -webkit-text-fill-color: var(--text) !important;
    opacity: 1 !important;}
.stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div, .stApp [data-baseweb="textarea"] {
    border: 1px solid var(--border) !important; border-radius: 8px !important;}
.stApp [data-baseweb="input"] *, .stApp [data-baseweb="select"] > div * {border-color: transparent !important;}
.stApp [data-baseweb="select"] svg, .stApp [data-testid="stNumberInput"] svg {
    fill: var(--text) !important; color: var(--text) !important;}
.stApp input::placeholder {color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important;}
.stApp input:disabled {-webkit-text-fill-color: var(--muted) !important;}
.stApp [data-baseweb="select"]:focus-within > div, .stApp [data-baseweb="input"]:focus-within {
    border-color: var(--accent) !important;}

/* Daftar pilihan yang muncul */
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="menu"], [data-testid="stTooltipContent"] {
    background: var(--pop) !important; border: 1px solid var(--border) !important;}
[data-baseweb="popover"] li, [data-baseweb="menu"] li {background: var(--pop) !important;}
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover,
[data-baseweb="popover"] li[aria-selected="true"] {background: var(--hover) !important;}
.stApp [data-testid="stAlert"], .stApp [data-testid="stAlert"] > div {
    background: var(--hasil) !important; border: 1px solid var(--border) !important;}
.stApp [data-testid="stSlider"] [role="slider"] {background: var(--accent) !important;}

/* Tab */
.stApp button[data-baseweb="tab"] * {color: var(--muted) !important; font-size:16px; font-weight:600;}
.stApp button[data-baseweb="tab"][aria-selected="true"] * {color: var(--accent) !important;}
[data-baseweb="tab-highlight"] {background: var(--accent) !important; height:3px !important;}
[data-baseweb="tab-border"] {background: var(--border) !important;}

/* Kotak bawaan */
div[data-testid="stVerticalBlockBorderWrapper"] {background: var(--card) !important;
    border: 1px solid var(--border) !important; border-radius: 10px !important;}

/* Tombol */
.stApp button[data-testid="stBaseButton-primary"], .stApp button[kind="primary"] {
    background: var(--btn) !important; border: none !important; border-radius: 6px !important;}
.stApp button[data-testid="stBaseButton-primary"] *, .stApp button[kind="primary"] * {color:#ffffff !important;}
.stApp button[data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"] {
    background: var(--input) !important; border: 1px solid var(--border) !important; border-radius: 6px !important;}

/* Teks abu-abu (keterangan) tetap terbaca */
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] *,
.stApp .kartu-l, .stApp .kartu-k, .stApp .sec-k, .stApp .bar-val, .stApp .footer,
.stApp .stat span {color: var(--muted) !important;}
.stApp [data-testid="stCaptionContainer"] {font-size:13.5px; line-height:1.5;}

/* ===== Panel Pengaturan (sidebar) ===== */
.panel-head {background: var(--banner); border-radius:10px; padding:16px 18px; margin:4px 0 14px;}
.stApp .panel-head .ph-t {color:#ffffff !important; font-size:20px; font-weight:900;}
.stApp .panel-head .ph-k {color:#cfd9ee !important; font-size:13px; margin-top:3px; line-height:1.4;}
.sec {display:flex; gap:10px; align-items:center; margin:2px 0 8px;}
.sec-no {width:28px; height:28px; border-radius:6px; background: var(--btn);
         display:flex; align-items:center; justify-content:center; font-weight:800; font-size:14px;}
.stApp .sec .sec-no {color:#ffffff !important;}
.sec-t {font-size:16px; font-weight:900;}
.sec-k {font-size:12px; line-height:1.3;}
.stat-grid {display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin-top:6px;}
.stat {background: var(--hasil); border-radius:8px; padding:8px 6px; text-align:center;}
.stat span {display:block; font-size:11px; font-weight:700; letter-spacing:.5px;}
.stat b {font-size:17px;}

/* ===== Komponen kustom ===== */
.topstrip {background: var(--top); border-radius: 8px 8px 0 0; padding: 7px 20px; font-size: 13px;}
.banner {background: var(--banner); border-radius: 0 0 8px 8px; padding: 22px 24px;
         display:flex; align-items:center; gap:16px; margin-bottom: 20px;}
.logo {width:52px; height:52px; border-radius:8px; background:#ffffff; display:flex;
       align-items:center; justify-content:center; font-weight:800; font-size:20px;}
.stApp .topstrip, .stApp .topstrip * {color:#cfd9ee !important;}
.stApp .banner .logo {color:#0b3d91 !important;}
.stApp .banner .b-judul {color:#ffffff !important; font-size:26px; font-weight:900; line-height:1.25;}
.stApp .banner .b-sub {color:#cfd9ee !important; font-size:15px; margin-top:4px;}
.note {background: var(--hasil); border-left:4px solid var(--accent); border-radius:6px;
       padding:12px 16px; font-size:15px; line-height:1.65; margin:6px 0 14px;}
.kartu {background: var(--card); border:1px solid var(--border); border-top:3px solid var(--accent);
        border-radius:8px; padding:16px 20px; height:100%;}
.kartu-l {font-size:14px; font-weight:700;}
.kartu-v {font-size:24px; font-weight:900; margin-top:4px;}
.kartu-k {font-size:13px; margin-top:8px; line-height:1.5;}
.seksi {border-left:4px solid var(--accent); border-bottom:1px solid var(--border);
        padding:6px 14px; font-size:19px; font-weight:900; margin:30px 0 10px;}
.tabel-wrap {overflow-x:auto; border:1px solid var(--border); border-radius:8px; background: var(--card);}
table.tabel {width:100%; border-collapse:collapse; font-size:15px;}
.stApp table.tabel th {background: var(--thbg) !important; color: var(--thtext) !important;
        padding:11px 12px; text-align:center !important; font-weight:700;}
.stApp table.tabel td {text-align:center; padding:9px 12px; border-top:1px solid var(--border);
        background: var(--card);}
.stApp table.tabel tr:nth-child(even) td {background: var(--stripe);}
.bar-row {display:flex; align-items:center; gap:12px; margin:10px 0;}
.bar-label {width:140px; font-size:14px;}
.bar-track {flex:1; height:12px; background: var(--hover); border-radius:6px; overflow:hidden;}
.bar-fill {height:100%; background: var(--accent); border-radius:6px;}
.bar-val {width:130px; text-align:right; font-size:14px;}
.hasil {background: var(--hasil); border-left:6px solid var(--accent); padding:16px 22px;
        border-radius:6px; margin:18px 0;}
.stApp .hasil .label {color: var(--hasiltext) !important; margin:0; font-size:14px;}
.stApp .hasil .nilai {color: var(--hasiltext) !important; margin:2px 0 0; font-size:30px; font-weight:900;}
.footer {text-align:center; font-size:13px; margin-top:36px; padding-top:14px; border-top:1px solid var(--border);}

@keyframes goyang {0%,100% {transform:translateX(0);} 20% {transform:translateX(-4px);}
    40% {transform:translateX(4px);} 60% {transform:translateX(-3px);} 80% {transform:translateX(3px);}}
.goyang {animation: goyang 0.3s;}
</style>
""", unsafe_allow_html=True)

SCRIPT = """
<script>
window.parent.__efekAktif = __AKTIF__;
function pasang() {
  if (window.__efekTombol) return;
  window.__efekTombol = true;
  let ctx;
  function bip() {
    try {
      ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = 660;
      g.gain.setValueAtTime(0.15, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.15);
      o.connect(g);
      g.connect(ctx.destination);
      o.start();
      o.stop(ctx.currentTime + 0.15);
    } catch (e) {}
  }
  document.addEventListener("click", function (e) {
    const btn = e.target.closest("button");
    if (!btn || window.__efekAktif === false) return;
    bip();
    if (navigator.vibrate) navigator.vibrate(80);
    btn.classList.remove("goyang");
    void btn.offsetWidth;
    btn.classList.add("goyang");
  }, true);
}
if (!window.parent.__efekTombol) {
  const s = window.parent.document.createElement("script");
  s.textContent = "(" + pasang.toString() + ")()";
  window.parent.document.head.appendChild(s);
}
</script>
"""
components.html(SCRIPT.replace("__AKTIF__", "true" if st.session_state.efek else "false"), height=0)


# ---------------- Fungsi tampilan ----------------
def kartu(label, nilai, ket=""):
    k = f'<div class="kartu-k">{ket}</div>' if ket else ""
    return (f'<div class="kartu"><div class="kartu-l">{label}</div>'
            f'<div class="kartu-v">{nilai}</div>{k}</div>')


def seksi(teks):
    st.markdown(f'<div class="seksi">{teks}</div>', unsafe_allow_html=True)


def penjelasan(teks):
    st.markdown(f'<div class="note"><b>Penjelasan.</b> {teks}</div>', unsafe_allow_html=True)


def judul_panel(no, teks, ket):
    st.markdown(
        f'<div class="sec"><span class="sec-no">{no}</span><div>'
        f'<div class="sec-t">{teks}</div><div class="sec-k">{ket}</div></div></div>',
        unsafe_allow_html=True)


def tabel(df):
    html = df.to_html(index=False, border=0, classes="tabel").replace("\n", "")
    return f'<div class="tabel-wrap">{html}</div>'


def batang(data, fmt):
    maks = max(v for _, v in data) or 1
    html = ""
    for label, v in data:
        html += (f'<div class="bar-row"><span class="bar-label">{label}</span>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{v / maks * 100:.1f}%"></div></div>'
                 f'<span class="bar-val">{fmt(v)}</span></div>')
    st.markdown(html, unsafe_allow_html=True)


# ---------------- Sidebar: Pengaturan ----------------
with st.sidebar:
    st.markdown(
        '<div class="panel-head"><div class="ph-t">Pengaturan</div>'
        '<div class="ph-k">Atur model, data, dan tampilan aplikasi.</div></div>',
        unsafe_allow_html=True)

    st.toggle("Mode gelap", key="gelap")
    st.caption("Mengganti tampilan antara tema terang dan tema gelap.")

    with st.container(border=True):
        judul_panel("1", "Model", "Pilih algoritma dan parameter")
        algo = st.radio("Algoritma", ["Random Forest", "Linear Regression"])
        st.caption("Random Forest menggabungkan banyak pohon keputusan dan umumnya lebih akurat. "
                   "Linear Regression adalah model garis lurus yang sederhana, dipakai sebagai pembanding.")
        pohon = st.slider("Jumlah pohon", 50, 300, 100, step=50, disabled=(algo != "Random Forest"))
        st.caption("Makin banyak pohon, hasil makin stabil tetapi pelatihan makin lama. "
                   "Hanya berlaku untuk Random Forest.")
        uji = st.slider("Data uji (%)", 10, 40, 20, step=5)
        st.caption("Porsi data yang disisihkan untuk menguji model. Sisanya dipakai untuk melatih model.")

    with st.container(border=True):
        judul_panel("2", "Data", "Pembersihan dan tampilan tabel")
        hapus = st.checkbox("Buang harga ekstrem (1% teratas)", value=True)
        st.caption("Membuang 1% harga tertinggi agar model tidak terganggu oleh data yang tidak wajar.")
        baris = st.selectbox("Jumlah baris tabel", [10, 25, 50, 100])
        st.caption("Banyaknya baris dataset yang ditampilkan pada tab Data.")

    with st.container(border=True):
        judul_panel("3", "Tampilan", "Efek saat tombol diklik")
        st.toggle("Bunyi dan getaran tombol", key="efek")
        st.caption("Efek bunyi, getaran, dan goyang saat tombol diklik. "
                   "Getaran hanya berfungsi di HP Android.")

    with st.container(border=True):
        judul_panel("4", "Lainnya", "Kelola data sesi")
        if st.button("Hapus riwayat prediksi", use_container_width=True):
            st.session_state.riwayat = []
        st.caption("Mengosongkan daftar prediksi pada tab Prediksi.")

try:
    df = muat_data(hapus)
except FileNotFoundError:
    st.error(f"File {FILE_DATA} tidak ditemukan. Taruh file itu di folder yang sama dengan app.py.")
    st.stop()

model, kolom, metrik, sampel = latih(hapus, algo, pohon, uji)

with st.sidebar:
    with st.container(border=True):
        judul_panel("✓", "Status model", f"Model aktif: {algo}")
        st.markdown(
            f'<div class="stat-grid">'
            f'<div class="stat"><span>R²</span><b>{metrik["r2"]:.3f}</b></div>'
            f'<div class="stat"><span>LATIH</span><b>{100 - uji}%</b></div>'
            f'<div class="stat"><span>UJI</span><b>{uji}%</b></div></div>',
            unsafe_allow_html=True)
        st.caption("R² makin dekat 1 berarti model makin akurat.")

# ---------------- Header ----------------
st.markdown(
    '<div class="topstrip">Tugas Machine Learning &nbsp;|&nbsp; Regresi Harga Rumah</div>'
    '<div class="banner"><div class="logo">RH</div><div>'
    '<div class="b-judul">Sistem Prediksi Harga Rumah</div>'
    '<div class="b-sub">Wilayah Jabodetabek · Berbasis machine learning</div>'
    '</div></div>',
    unsafe_allow_html=True)

penjelasan("Aplikasi ini memperkirakan harga rumah di Jabodetabek berdasarkan kota, jumlah kamar, dan luas "
           "bangunan. Gunakan empat tab di bawah: <b>Data</b> untuk melihat data yang dipakai, "
           "<b>Evaluasi Model</b> untuk melihat seberapa akurat model, <b>Prediksi</b> untuk menghitung "
           "harga rumah, dan <b>Tentang</b> untuk keterangan lengkap. Pengaturan model ada di panel kiri.")

tab_data, tab_eval, tab_pred, tab_info = st.tabs(["Data", "Evaluasi Model", "Prediksi", "Tentang"])

# ---------------- Tab Data ----------------
with tab_data:
    penjelasan("Tab ini menampilkan data mentah yang dipakai untuk melatih model. Data berasal dari iklan "
               "rumah dijual, sehingga setiap baris mewakili satu rumah.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(kartu("Jumlah data", f"{len(df):,}".replace(",", "."),
                      "Banyaknya rumah (baris) yang dipakai setelah data dibersihkan."), unsafe_allow_html=True)
    c2.markdown(kartu("Jumlah atribut", len(df.columns),
                      "Banyaknya kolom: satu harga (target) dan lima fitur."), unsafe_allow_html=True)
    c3.markdown(kartu("Rata-rata harga", rupiah(df["price_in_rp"].mean()),
                      "Harga rata-rata seluruh rumah pada data."), unsafe_allow_html=True)

    seksi("Dataset")
    penjelasan("Kolom <b>Harga</b> adalah nilai yang ingin diprediksi (disebut target). Kolom lainnya "
               "(kota, kamar tidur, kamar mandi, luas tanah, luas bangunan) adalah fitur, yaitu informasi "
               "yang dipakai model untuk menebak harga. Jumlah baris yang tampil diatur di panel Pengaturan.")
    d = df.head(baris).copy()
    for c in ["bedrooms", "bathrooms", "land_size_m2", "building_size_m2"]:
        d[c] = d[c].astype(int)
    d["price_in_rp"] = d["price_in_rp"].map(rupiah)
    st.markdown(tabel(d.rename(columns=NAMA)), unsafe_allow_html=True)

    seksi("Ringkasan statistik")
    penjelasan("Tabel ini merangkum sebaran tiap atribut. <b>Rata-rata</b> adalah nilai tengah hitungan, "
               "<b>Minimum</b> dan <b>Maksimum</b> adalah nilai terkecil dan terbesar, sedangkan "
               "<b>Median</b> adalah nilai yang tepat di tengah data dan tidak mudah terpengaruh data ekstrem.")
    desc = df.describe().loc[["mean", "min", "50%", "max"]].T
    baris_ring = []
    for atribut, r in desc.iterrows():
        f = rupiah if atribut == "price_in_rp" else (lambda v: f"{v:,.1f}")
        baris_ring.append({"Atribut": NAMA[atribut], "Rata-rata": f(r["mean"]),
                           "Minimum": f(r["min"]), "Median": f(r["50%"]), "Maksimum": f(r["max"])})
    st.markdown(tabel(pd.DataFrame(baris_ring)), unsafe_allow_html=True)

    seksi("Rata-rata harga per kota")
    penjelasan("Panjang batang membandingkan harga rata-rata rumah di tiap kota. Batang yang lebih panjang "
               "berarti harga rata-rata di kota itu lebih tinggi. Inilah alasan kota dipakai sebagai salah "
               "satu fitur model.")
    rata = df.groupby("city")["price_in_rp"].mean().sort_values(ascending=False)
    batang(list(rata.items()), rupiah)

# ---------------- Tab Evaluasi ----------------
with tab_eval:
    penjelasan("Evaluasi mengukur seberapa baik model menebak harga. Model diuji memakai <b>data uji</b>, "
               "yaitu rumah yang tidak dipakai saat pelatihan, lalu tebakan model dibandingkan dengan "
               "harga aslinya. Hasil di bawah berubah mengikuti pengaturan di panel kiri.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(kartu("R² (akurasi)", f"{metrik['r2']:.3f}",
                      "Seberapa besar variasi harga yang bisa dijelaskan model. Skala 0 sampai 1, "
                      "makin dekat 1 makin baik."), unsafe_allow_html=True)
    c2.markdown(kartu("MAE", rupiah(metrik["mae"]),
                      "Rata-rata selisih antara prediksi dan harga asli. Makin kecil makin baik."),
                unsafe_allow_html=True)
    c3.markdown(kartu("RMSE", rupiah(metrik["rmse"]),
                      "Mirip MAE tetapi memberi hukuman lebih besar pada kesalahan yang besar. "
                      "Makin kecil makin baik."), unsafe_allow_html=True)

    seksi("Perbandingan algoritma")
    penjelasan("Dua algoritma dilatih dengan data yang sama lalu dibandingkan. Algoritma dengan R² lebih "
               "tinggi serta MAE dan RMSE lebih rendah adalah yang lebih baik untuk data ini.")
    rows = []
    for nm in ["Linear Regression", "Random Forest"]:
        m = latih(hapus, nm, pohon, uji)[2]
        rows.append({"Algoritma": nm + (" (aktif)" if nm == algo else ""),
                     "R²": f"{m['r2']:.3f}", "MAE": rupiah(m["mae"]), "RMSE": rupiah(m["rmse"])})
    st.markdown(tabel(pd.DataFrame(rows)), unsafe_allow_html=True)

    seksi("Fitur paling berpengaruh")
    penjelasan("Bagian ini menunjukkan fitur mana yang paling menentukan harga menurut model. Makin panjang "
               "batang, makin besar pengaruh fitur tersebut terhadap hasil prediksi. Nilainya dalam persen "
               "dan jika dijumlahkan menjadi 100%.")
    if algo == "Random Forest":
        pentingnya = pd.Series(model.feature_importances_, index=kolom)
        kota_total = pentingnya[[k for k in kolom if k.startswith("city_")]].sum()
        pentingnya = pentingnya[[k for k in kolom if not k.startswith("city_")]]
        pentingnya["city"] = kota_total
        pentingnya = pentingnya.sort_values(ascending=False)
        batang([(NAMA[k], v) for k, v in pentingnya.items()], lambda v: f"{v * 100:.1f}%")
    else:
        st.caption("Pengaruh fitur hanya tersedia untuk Random Forest. Pilih algoritma tersebut di panel Pengaturan.")

    seksi("Contoh prediksi dan harga asli")
    penjelasan("Beberapa rumah dari data uji ditampilkan beserta prediksinya. Kolom <b>Selisih</b> adalah "
               "prediksi dikurangi harga asli. Tanda plus berarti model menebak lebih tinggi dari harga asli, "
               "tanda minus berarti lebih rendah.")
    s = sampel.copy()
    s["selisih"] = s["prediksi"] - s["price_in_rp"]
    tampil = pd.DataFrame({
        "Kota": s["city"], "Luas tanah (m²)": s["land_size_m2"].astype(int),
        "Harga asli": s["price_in_rp"].map(rupiah),
        "Prediksi": s["prediksi"].map(rupiah),
        "Selisih": s["selisih"].map(lambda v: ("+" if v >= 0 else "-") + rupiah(abs(v))),
    })
    st.markdown(tabel(tampil), unsafe_allow_html=True)

# ---------------- Tab Prediksi ----------------
with tab_pred:
    penjelasan("Isi data rumah yang ingin diperkirakan harganya, lalu tekan tombol <b>Prediksi harga</b>. "
               "Model yang dipakai adalah model yang sedang aktif di panel Pengaturan.")
    kota = sorted([k.replace("city_", "", 1) for k in kolom if k.startswith("city_")])
    with st.container(border=True):
        st.subheader("Data rumah")
        city = st.selectbox("Kota", kota)
        st.caption("Lokasi rumah. Kota sangat memengaruhi harga.")
        a, b = st.columns(2)
        bedrooms = a.number_input("Kamar tidur", 1, 10, 3)
        bathrooms = b.number_input("Kamar mandi", 1, 10, 2)
        land = a.number_input("Luas tanah (m²)", 20, 2000, 100)
        building = b.number_input("Luas bangunan (m²)", 20, 2000, 80)
        st.caption("Luas tanah adalah seluruh lahan, sedangkan luas bangunan adalah bagian yang dibangun. "
                   "Keduanya dalam meter persegi.")
        klik = st.button("Prediksi harga", type="primary", use_container_width=True)

    if klik:
        data = pd.DataFrame([{"bedrooms": bedrooms, "bathrooms": bathrooms,
                              "land_size_m2": land, "building_size_m2": building}])
        data = data.reindex(columns=kolom, fill_value=0).astype(float)
        if f"city_{city}" in data.columns:
            data[f"city_{city}"] = 1.0
        hasil = max(float(model.predict(data)[0]), 0.0)

        rentang = "Tidak tersedia"
        if algo == "Random Forest":
            x = data.to_numpy()
            semua = np.array([t.predict(x)[0] for t in model.estimators_])
            bawah, atas = np.percentile(semua, [10, 90])
            rentang = f"{rupiah(bawah)} – {rupiah(atas)}"

        st.session_state.riwayat.insert(0, {
            "Kota": city, "Kamar tidur": bedrooms, "Kamar mandi": bathrooms,
            "Luas tanah (m²)": land, "Luas bangunan (m²)": building,
            "Model": algo, "Estimasi harga": rupiah(hasil)})

        st.markdown(f'<div class="hasil"><p class="label">Estimasi harga rumah</p>'
                    f'<p class="nilai">{rupiah(hasil)}</p></div>', unsafe_allow_html=True)
        penjelasan("Angka di atas adalah perkiraan harga berdasarkan pola pada data tahun 2022. "
                   "Harga sebenarnya bisa berbeda karena kondisi bangunan, lokasi detail, dan perubahan harga pasar.")
        m1, m2, m3 = st.columns(3)
        m1.markdown(kartu("Harga per m² bangunan", rupiah(hasil / building),
                          "Estimasi harga dibagi luas bangunan, berguna untuk membandingkan antar rumah."),
                    unsafe_allow_html=True)
        m2.markdown(kartu("Rentang wajar", f'<span style="font-size:16px">{rentang}</span>',
                          "Batas bawah dan atas dari 80% perkiraan pohon pada Random Forest. "
                          "Harga yang wajar kemungkinan berada di rentang ini."), unsafe_allow_html=True)
        m3.markdown(kartu("Lokasi", city, "Kota yang dipilih pada formulir."), unsafe_allow_html=True)

    seksi("Riwayat prediksi")
    penjelasan("Daftar prediksi yang sudah kamu buat pada sesi ini (maksimal 10 terbaru). "
               "Riwayat akan hilang jika halaman dimuat ulang atau tombol hapus riwayat ditekan.")
    if st.session_state.riwayat:
        st.markdown(tabel(pd.DataFrame(st.session_state.riwayat[:10])), unsafe_allow_html=True)
    else:
        st.caption("Belum ada prediksi. Isi data rumah lalu klik Prediksi harga.")

# ---------------- Tab Tentang ----------------
with tab_info:
    with st.container(border=True):
        st.subheader("Tujuan")
        st.write("Aplikasi ini dibuat untuk memperkirakan harga rumah di wilayah Jabodetabek dengan "
                 "machine learning, sekaligus membandingkan dua algoritma regresi.")

    with st.container(border=True):
        st.subheader("Data")
        st.write("Sumber: Daftar Harga Rumah Jabodetabek di Kaggle, berasal dari iklan rumah123.com tahun 2022. "
                 "Fitur yang dipakai: kota, kamar tidur, kamar mandi, luas tanah, dan luas bangunan. "
                 "Targetnya adalah harga rumah.")

    with st.container(border=True):
        st.subheader("Alur kerja")
        st.markdown(
            "1. **Pengumpulan data:** file CSV dibaca dari Kaggle.\n"
            "2. **Pembersihan data:** baris yang kosong dibuang, dan harga ekstrem dapat dibuang lewat Pengaturan.\n"
            "3. **Pembagian data:** data dipisah menjadi data latih dan data uji.\n"
            "4. **Pelatihan:** model belajar pola hubungan fitur dan harga dari data latih.\n"
            "5. **Evaluasi:** model diuji pada data uji dan diukur dengan R², MAE, dan RMSE.\n"
            "6. **Prediksi:** model dipakai untuk memperkirakan harga rumah baru.")

    with st.container(border=True):
        st.subheader("Algoritma")
        st.markdown(
            "- **Random Forest:** gabungan banyak pohon keputusan, hasilnya adalah rata-rata semua pohon. "
            "Umumnya lebih akurat dan mampu menangkap pola yang tidak lurus.\n"
            "- **Linear Regression:** mencari garis lurus terbaik antara fitur dan harga. "
            "Sederhana dan cepat, dipakai sebagai pembanding.")

    with st.container(border=True):
        st.subheader("Keterbatasan")
        st.write("Hasil hanya perkiraan. Data berasal dari tahun 2022 sehingga belum mencerminkan kenaikan harga "
                 "terbaru. Model juga tidak mengetahui kondisi bangunan, jarak ke fasilitas, atau alamat detail.")

st.markdown('<div class="footer">Sistem Prediksi Harga Rumah Jabodetabek · '
            'Sumber data: Kaggle (rumah123.com, 2022)</div>', unsafe_allow_html=True)
