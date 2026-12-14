import json
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------------------
# Konfigurasi dan gaya visual
# ------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Deteksi Fraud Model | Kelompok 04",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#243F78"
BLUE = "#4969A8"
PALE_BLUE = "#E8EEFA"
ORANGE = "#E59A45"
RED = "#C65C5C"
GREEN = "#3E8C70"
INK = "#25324A"
MUTED = "#6B7890"

st.html(
    f"""
    <style>
      :root {{ color-scheme: light; }}
      html, body {{ background: #F5F7FC !important; color: {INK} !important; }}
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background: #F5F7FC !important; color: {INK} !important;
      }}
      header[data-testid="stHeader"] {{ background: transparent !important; }}
      [data-testid="stToolbar"] {{ background: transparent !important; }}
      .block-container {{ padding-top: 2.75rem; padding-bottom: 2.5rem; max-width: 1500px; }}

      [data-testid="stSidebar"] {{
        background: #EDF1FA !important;
        border-right: 1px solid #D9E1F0;
        color: {INK} !important;
      }}
      [data-testid="stSidebar"] * {{ color: {INK} !important; }}
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: {MUTED} !important; }}

      /* Teks utama dan label widget */
      [data-testid="stAppViewContainer"] p,
      [data-testid="stAppViewContainer"] label,
      [data-testid="stAppViewContainer"] li,
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {{
        color: {INK};
      }}
      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {MUTED} !important; }}
      [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{ color: {INK} !important; }}
      [data-testid="stSelectbox"] label, [data-testid="stSlider"] label,
      [data-testid="stCheckbox"] label, [data-testid="stMultiSelect"] label {{ color: {INK} !important; }}

      /* Kotak selectbox, multiselect, dan menu dropdown */
      div[data-baseweb="select"] > div {{
        background-color: #FFFFFF !important;
        border-color: #C9D4E8 !important;
        color: {INK} !important;
      }}
      div[data-baseweb="select"] *,
      div[data-baseweb="popover"] *,
      ul[role="listbox"] li {{
        color: {INK} !important;
      }}
      div[data-baseweb="popover"] > div,
      ul[role="listbox"] {{
        background-color: #FFFFFF !important;
      }}
      span[data-baseweb="tag"] {{
        background-color: {PALE_BLUE} !important;
        color: {NAVY} !important;
      }}

      /* Kotak alert st.info */
      [data-testid="stAlert"] {{
        background-color: {PALE_BLUE} !important;
        border: 1px solid #C5D4F0 !important;
        border-radius: 10px !important;
      }}
      [data-testid="stAlert"] * {{
        color: {INK} !important;
      }}

      /* Kartu KPI */
      [data-testid="stMetric"] {{
        background: #FFFFFF !important; border: 1px solid #E0E6F1;
        border-radius: 12px; padding: 14px 16px;
        box-shadow: 0 2px 8px rgba(31,52,91,.04);
      }}
      [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {{ color: {MUTED} !important; }}
      [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ color: {NAVY} !important; }}
      [data-testid="stMetricDelta"] {{ color: {MUTED} !important; }}

      h1, h2, h3 {{ color: {NAVY} !important; }}
      .hero {{ background: linear-gradient(110deg, {NAVY}, {BLUE}); color: white;
        padding: 22px 26px; border-radius: 16px; margin-bottom: 18px; }}
      .hero h1 {{ color: white !important; font-size: 1.8rem; margin: 0 0 5px 0; }}
      .hero p {{ color: #E9EFFB !important; margin: 0; font-size: .95rem; }}
      .section-note {{ color: {MUTED} !important; font-size: .88rem; margin-top: -8px; }}
      .status-ok {{ color: {GREEN} !important; font-weight: 700; }}
      .status-warn {{ color: {RED} !important; font-weight: 700; }}
      .small-note {{ color: {MUTED} !important; font-size: .82rem; }}
      div[data-testid="stDataFrame"] {{
        background: #FFFFFF !important;
        border: 1px solid #E0E6F1;
        border-radius: 10px;
      }}
      div.stDownloadButton > button {{
        background-color: #FFFFFF !important;
        color: {NAVY} !important;
        border-radius: 8px;
        border: 1px solid #C9D4E8 !important;
      }}
      div.stDownloadButton > button:hover {{
        background-color: {PALE_BLUE} !important;
        border-color: {BLUE} !important;
      }}
      hr {{ border-color: #DEE5F0 !important; }}
    </style>
    """
)

# ------------------------------------------------------------
# Lokasi data untuk deployment GitHub / Streamlit Community Cloud
# ------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
DATA_DIR = ROOT_DIR / "data"
SAMPLE_DIR = DATA_DIR / "sample"
RAW_DIR = DATA_DIR / "raw"


def _pick_existing(candidates: list[Path], default: Path) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return default


DATA_BUNDLE_FILE = _pick_existing(
    [
        DATA_DIR / "dashboard_data.zip",
        RAW_DIR / "dashboard_data.zip",
        SAMPLE_DIR / "dashboard_data_sample.zip",
    ],
    DATA_DIR / "dashboard_data.zip",
)
PREDICTION_CSV = _pick_existing(
    [
        RESULTS_DIR / "prediksi_dashboard.csv",
        DATA_DIR / "prediksi_dashboard.csv",
        SAMPLE_DIR / "prediksi_dashboard_sample.csv",
    ],
    RESULTS_DIR / "prediksi_dashboard.csv",
)
PREDICTION_GZ = _pick_existing(
    [
        RESULTS_DIR / "prediksi_dashboard.csv.gz",
        DATA_DIR / "prediksi_dashboard.csv.gz",
        SAMPLE_DIR / "prediksi_dashboard_sample.csv.gz",
    ],
    RESULTS_DIR / "prediksi_dashboard.csv.gz",
)
FEATURE_FILE = _pick_existing(
    [
        RESULTS_DIR / "feature_importance_improved.csv",
        DATA_DIR / "feature_importance_improved.csv",
        SAMPLE_DIR / "feature_importance_sample.csv",
    ],
    RESULTS_DIR / "feature_importance_improved.csv",
)
METADATA_FILE = _pick_existing(
    [
        RESULTS_DIR / "model_metadata_improved.json",
        DATA_DIR / "model_metadata_improved.json",
        SAMPLE_DIR / "model_metadata_sample.json",
    ],
    RESULTS_DIR / "model_metadata_improved.json",
)


def _file_signature(path: Path):
    if not path.exists():
        return (str(path), None, None)
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def _csv_from_bytes(payload: bytes, member_name: str) -> pd.DataFrame:
    compression = "gzip" if member_name.lower().endswith(".gz") else None
    return pd.read_csv(BytesIO(payload), compression=compression, low_memory=False)


@st.cache_data(show_spinner="Memuat data hasil pemodelan Kelompok 04...")
def load_dashboard_files(bundle_path: str, bundle_sig, pred_csv_path: str,
                         pred_csv_sig, pred_gz_path: str, pred_gz_sig,
                         feature_path: str, feature_sig, metadata_path: str,
                         metadata_sig):
    bundle = Path(bundle_path)
    if bundle.exists():
        try:
            with ZipFile(bundle, "r") as archive:
                members = archive.namelist()
                by_basename = {Path(name).name: name for name in members if not name.endswith("/")}
                pred_name = next((by_basename[n] for n in
                                  ("prediksi_dashboard.csv.gz", "prediksi_dashboard.csv")
                                  if n in by_basename), None)
                feature_name = by_basename.get("feature_importance_improved.csv")
                metadata_name = by_basename.get("model_metadata_improved.json")
                if pred_name is None or feature_name is None:
                    raise FileNotFoundError(
                        "Arsip zip harus berisi prediksi_dashboard.csv.gz (atau .csv) "
                        "dan feature_importance_improved.csv."
                    )
                df = _csv_from_bytes(archive.read(pred_name), pred_name)
                fi = pd.read_csv(BytesIO(archive.read(feature_name)), low_memory=False)
                metadata = json.loads(archive.read(metadata_name).decode("utf-8")) if metadata_name else {}
                return df, fi, metadata
        except (BadZipFile, KeyError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Tidak dapat membaca arsip zip dashboard: {exc}") from exc

    pred_gz = Path(pred_gz_path)
    pred_csv = Path(pred_csv_path)
    feature = Path(feature_path)
    metadata_file = Path(metadata_path)
    if pred_gz.exists():
        df = pd.read_csv(pred_gz, compression="gzip", low_memory=False)
    elif pred_csv.exists():
        df = pd.read_csv(pred_csv, low_memory=False)
    else:
        raise FileNotFoundError(
            "Data prediksi tidak ditemukan di results/, data/, maupun data/sample/. "
            "Jalankan 'bash scripts/run_pipeline.sh' terlebih dahulu."
        )
    if not feature.exists():
        raise FileNotFoundError("File feature importance tidak ditemukan di results/, data/, maupun data/sample/.")
    fi = pd.read_csv(feature, low_memory=False)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.exists() else {}
    return df, fi, metadata


try:
    df, fi, metadata = load_dashboard_files(
        str(DATA_BUNDLE_FILE), _file_signature(DATA_BUNDLE_FILE),
        str(PREDICTION_CSV), _file_signature(PREDICTION_CSV),
        str(PREDICTION_GZ), _file_signature(PREDICTION_GZ),
        str(FEATURE_FILE), _file_signature(FEATURE_FILE),
        str(METADATA_FILE), _file_signature(METADATA_FILE),
    )
except Exception as exc:
    st.error("Berkas data dashboard belum lengkap atau tidak dapat dibaca.")
    st.markdown(
        "Jalankan **`bash scripts/run_pipeline.sh`** terlebih dahulu untuk menghasilkan "
        "berkas prediksi, *feature importance*, dan metadata model di folder **`results/`**, "
        "atau letakkan berkas sampel pada **`data/sample/`**."
    )
    st.code(str(RESULTS_DIR), language="text")
    st.exception(exc)
    st.stop()

# Normalisasi nama kolom dan validasi minimum
if "Class" not in df.columns and "label" in df.columns:
    df = df.rename(columns={"label": "Class"})
if "p_fraud" not in df.columns:
    for candidate in ["prob_fraud", "fraud_probability", "Probabilitas Fraud"]:
        if candidate in df.columns:
            df = df.rename(columns={candidate: "p_fraud"})
            break

required = {"Class", "p_fraud", "Amount"}
missing = sorted(required - set(df.columns))
if missing:
    st.error(f"Kolom wajib pada prediksi belum tersedia: {', '.join(missing)}")
    st.stop()

for col in ["Class", "p_fraud", "Amount"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Class", "p_fraud", "Amount"]).copy()
df["Class"] = df["Class"].astype(int)
df["p_fraud"] = df["p_fraud"].clip(0, 1)
if not set(df["Class"].unique()).issubset({0, 1}):
    st.error("Kolom Class harus berisi label 0 (normal) dan 1 (fraud).")
    st.stop()
if df["Class"].nunique() < 2:
    st.error("Data evaluasi harus memuat kedua kelas (normal dan fraud) agar ROC-AUC dapat dihitung.")
    st.stop()

if "HourOfDay" not in df.columns and "Time" in df.columns:
    df["HourOfDay"] = (np.floor(pd.to_numeric(df["Time"], errors="coerce") / 3600) % 24)

if not {"Fitur", "Importance"}.issubset(fi.columns):
    st.error("Kolom 'Fitur' dan 'Importance' tidak ditemukan pada feature_importance_improved.csv.")
    st.stop()
fi["Importance"] = pd.to_numeric(fi["Importance"], errors="coerce")
fi = fi.dropna(subset=["Fitur", "Importance"]).sort_values("Importance", ascending=False)
fi = fi.drop(columns=["Kategori"], errors="ignore")

try:
    default_threshold = float(metadata.get("optimal_threshold_f1", 0.60))
except (TypeError, ValueError):
    default_threshold = 0.60
default_threshold = min(max(default_threshold, 0.01), 0.99)

# ------------------------------------------------------------
# Header dan kontrol threshold
# ------------------------------------------------------------
st.html(
    """
    <div class="hero">
      <h1>Dashboard Deteksi Fraud Model</h1>
      <p>Kelompok 04 · Mahadata (IF25-40402) · Random Forest dengan pipeline PySpark</p>
    </div>
    """
)
st.html(
    f"""
    <div style="background:{PALE_BLUE}; border:1px solid #C5D4F0; border-left:4px solid {BLUE};
                color:{INK}; padding:14px 18px; border-radius:10px; margin-bottom:14px; font-size:.92rem;">
      Dashboard demonstrasi Kelompok 04. Data yang ditampilkan merupakan hasil prediksi pada
      data uji, bukan aliran transaksi bank secara real-time. Label aktual digunakan untuk evaluasi.
    </div>
    """
)

with st.sidebar:
    st.markdown("### Pengaturan Dashboard")
    st.caption("Pengaturan di bawah memengaruhi daftar alert dan hasil klasifikasi pada data uji.")
    max_rows = st.selectbox("Jumlah baris antrean yang ditampilkan", [10, 25, 50, 100, 250], index=2)
    show_all_features = st.checkbox("Tampilkan seluruh fitur V1–V28", value=False)
    st.divider()
    st.markdown("### Informasi Model")
    st.write("**Algoritma:** Random Forest")
    params = metadata.get("best_rf_params", {})
    if params:
        st.write(f"**Jumlah pohon:** {params.get('numTrees', '—')}")
        st.write(f"**Max depth:** {params.get('maxDepth', '—')}")
    st.write(f"**Jumlah data uji:** {len(df):,}")
    st.write("**Label:** 0 = Normal · 1 = Fraud")

st.subheader("KPI Metrik & Pengaturan Ambang")
st.html("<p class='section-note'>Geser ambang probabilitas untuk mensimulasikan sensitivitas deteksi dan jumlah alarm transaksi.</p>")
threshold = st.slider(
    "Threshold probabilitas fraud",
    min_value=0.01,
    max_value=0.99,
    value=default_threshold,
    step=0.01,
    format="%.2f",
    help="Transaksi dengan p_fraud lebih besar atau sama dengan threshold akan diklasifikasikan sebagai fraud.",
)

# ------------------------------------------------------------
# Perhitungan metrik dinamis dari label aktual dan probabilitas
# ------------------------------------------------------------
y_true = df["Class"].to_numpy(dtype=int)
p_score = df["p_fraud"].to_numpy(dtype=float)
y_pred = (p_score >= threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_true, p_score)
pr_auc = None
try:
    from sklearn.metrics import average_precision_score
    pr_auc = average_precision_score(y_true, p_score)
except Exception:
    pass

def target_status(value, target):
    return "Tercapai" if value >= target else "Belum tercapai"


def apply_plot_theme(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", color=INK, size=12),
        legend=dict(font=dict(color=INK)),
    )
    fig.update_xaxes(
        title_font=dict(color=INK), tickfont=dict(color=INK),
        gridcolor="#E8EDF5", zerolinecolor="#D7DFEB",
        linecolor="#D7DFEB", automargin=True,
    )
    fig.update_yaxes(
        title_font=dict(color=INK), tickfont=dict(color=INK),
        gridcolor="#E8EDF5", zerolinecolor="#D7DFEB",
        linecolor="#D7DFEB", automargin=True,
    )
    return fig

kpi_specs = [
    ("Recall", recall, 0.80, "Sensitivitas deteksi fraud"),
    ("F1-Score", f1, 0.80, "Keseimbangan precision dan recall"),
    ("ROC-AUC", roc_auc, 0.97, "Kemampuan membedakan dua kelas"),
    ("Precision", precision, None, "Ketepatan alarm fraud"),
]
cols = st.columns(4)
for col, (name, value, target, desc) in zip(cols, kpi_specs):
    with col:
        st.metric(name, f"{value:.2%}")
        if target is not None:
            status = target_status(value, target)
            css = "status-ok" if value >= target else "status-warn"
            st.html(f"<div class='{css}'>{status} · Target ≥ {target:.0%}</div>")
        else:
            st.html(f"<div class='small-note'>{desc}</div>")
        if target is not None:
            st.html(f"<div class='small-note'>{desc}</div>")

st.caption(
    f"Threshold aktif: {threshold:.2f} · ROC-AUC dihitung dari skor probabilitas sehingga tidak berubah ketika threshold digeser."
)

st.markdown("### Ringkasan Alert berdasarkan Threshold")
summary_cols = st.columns(5)
summary_values = [
    ("Total transaksi uji", len(df)),
    ("Total alert", int(tp + fp)),
    ("Fraud terdeteksi (TP)", int(tp)),
    ("Alarm palsu (FP)", int(fp)),
    ("Fraud terlewat (FN)", int(fn)),
]
for col, (label, value) in zip(summary_cols, summary_values):
    with col:
        st.metric(label, f"{value:,}")

# ------------------------------------------------------------
# Grafik kontribusi fitur dan distribusi probabilitas
# ------------------------------------------------------------
st.divider()
st.subheader("Grafik Kontribusi Fitur & Distribusi Probabilitas")
left, right = st.columns([1.15, 1])
with left:
    st.markdown("**Feature Importance (15 fitur teratas)**")
    top_fi = fi.head(15).sort_values("Importance", ascending=True)
    fig_fi = go.Figure(go.Bar(
        x=top_fi["Importance"],
        y=top_fi["Fitur"],
        orientation="h",
        marker_color=BLUE,
        hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
    ))
    fig_fi.update_layout(
        height=430, margin=dict(l=10, r=15, t=15, b=35),
        xaxis_title="Feature Importance", yaxis_title="",
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=INK),
    )
    apply_plot_theme(fig_fi)
    st.plotly_chart(fig_fi, use_container_width=True)
    st.caption("Semakin tinggi nilai importance, semakin besar kontribusi relatif fitur terhadap keputusan model.")

with right:
    st.markdown("**Distribusi Hasil Prediksi**")
    prediction_counts = pd.Series(y_pred).value_counts().reindex([0, 1], fill_value=0)
    pie_df = pd.DataFrame({
        "Kategori": ["Prediksi Normal", "Prediksi Fraud"],
        "Jumlah": [int(prediction_counts.loc[0]), int(prediction_counts.loc[1])],
    })
    fig_pie = px.pie(
        pie_df, names="Kategori", values="Jumlah", hole=0.58,
        color="Kategori",
        color_discrete_map={"Prediksi Normal": BLUE, "Prediksi Fraud": ORANGE},
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+value")
    fig_pie.update_layout(
        height=300, margin=dict(l=10, r=10, t=15, b=15),
        paper_bgcolor="white", font=dict(color=INK), legend_title_text="",
    )
    apply_plot_theme(fig_pie)
    st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("**Sebaran skor probabilitas fraud**")
    hist_df = pd.DataFrame({"Probabilitas Fraud": p_score, "Kelas aktual": np.where(y_true == 1, "Fraud", "Normal")})
    fig_hist = px.histogram(
        hist_df, x="Probabilitas Fraud", color="Kelas aktual", nbins=35,
        barmode="overlay", opacity=0.72,
        color_discrete_map={"Normal": BLUE, "Fraud": ORANGE},
    )
    fig_hist.add_vline(x=threshold, line_dash="dash", line_color=RED,
                       annotation_text=f"Threshold {threshold:.2f}")
    fig_hist.update_layout(
        height=300, margin=dict(l=10, r=10, t=15, b=35),
        paper_bgcolor="white", plot_bgcolor="white",
        xaxis_title="Skor probabilitas", yaxis_title="Jumlah transaksi",
        legend_title_text="Kelas aktual", font=dict(color=INK),
    )
    apply_plot_theme(fig_hist)
    st.plotly_chart(fig_hist, use_container_width=True)

# ------------------------------------------------------------
# Confusion matrix
# ------------------------------------------------------------
st.divider()
st.subheader("Matriks Evaluasi Model")
cm_col, info_col = st.columns([1, 1.15])
with cm_col:
    cm = np.array([[tn, fp], [fn, tp]])
    cm_labels = np.array([[f"TN<br>{tn:,}", f"FP<br>{fp:,}"], [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]])
    fig_cm = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Prediksi Normal", "Prediksi Fraud"],
        y=["Aktual Normal", "Aktual Fraud"],
        colorscale="Blues", showscale=False,
        text=cm_labels, texttemplate="%{text}",
        hovertemplate="%{y} · %{x}<br>Jumlah: %{z:,}<extra></extra>",
    ))
    fig_cm.update_layout(height=310, margin=dict(l=10, r=10, t=10, b=10),
                         paper_bgcolor="white", font=dict(color=INK))
    apply_plot_theme(fig_cm)
    st.plotly_chart(fig_cm, use_container_width=True)
with info_col:
    st.markdown("**Interpretasi hasil pada threshold aktif**")
    st.write(f"- **True Positive (TP):** {tp:,} transaksi fraud berhasil terdeteksi.")
    st.write(f"- **False Positive (FP):** {fp:,} transaksi normal mendapat alarm fraud.")
    st.write(f"- **False Negative (FN):** {fn:,} transaksi fraud belum terdeteksi.")
    st.write(f"- **True Negative (TN):** {tn:,} transaksi normal terklasifikasi benar.")
    if pr_auc is not None:
        st.metric("PR-AUC (tambahan)", f"{pr_auc:.4f}")
    st.html("<p class='small-note'>ROC-AUC dan PR-AUC menggunakan skor probabilitas, sedangkan confusion matrix mengikuti threshold yang sedang dipilih.</p>")

# ------------------------------------------------------------
# Fraud Alert Queue
# ------------------------------------------------------------
st.divider()
st.subheader("Tabel Antrean Peringatan Transaksi (Fraud Alert Queue)")
st.html(
    "<p class='section-note'>Daftar transaksi pada data uji yang melewati threshold, diurutkan dari probabilitas fraud tertinggi. Label aktual hanya tersedia karena bagian ini merupakan evaluasi data uji.</p>"
)
alerts = df.loc[y_pred == 1].copy()
alerts["Probabilitas Fraud"] = alerts["p_fraud"]
alerts["Prediksi Model"] = "Fraud"
alerts["Kelas Aktual"] = np.where(alerts["Class"] == 1, "Fraud", "Normal")
alerts["Prioritas"] = np.select(
    [alerts["p_fraud"] >= 0.90, alerts["p_fraud"] >= 0.75],
    ["Tinggi", "Sedang"], default="Ditinjau",
)
alerts = alerts.sort_values("p_fraud", ascending=False)

filter_col1, filter_col2 = st.columns([1, 1])
with filter_col1:
    priority_options = st.multiselect(
        "Filter prioritas", ["Tinggi", "Sedang", "Ditinjau"],
        default=["Tinggi", "Sedang", "Ditinjau"],
    )
with filter_col2:
    min_amount = float(max(0, alerts["Amount"].min())) if len(alerts) else 0.0
    max_amount = float(alerts["Amount"].max()) if len(alerts) else 0.0
    if max_amount > min_amount:
        amount_range = st.slider("Rentang Amount pada antrean", min_amount, max_amount,
                                 (min_amount, max_amount))
    else:
        amount_range = (min_amount, max_amount)

alerts_view = alerts[alerts["Prioritas"].isin(priority_options)].copy()
if len(alerts_view) and max_amount > min_amount:
    alerts_view = alerts_view[alerts_view["Amount"].between(amount_range[0], amount_range[1])]

base_columns = [c for c in ["row_id", "Amount", "HourOfDay", "Probabilitas Fraud", "Prioritas", "Prediksi Model", "Kelas Aktual"] if c in alerts_view.columns]
feature_columns = [f"V{i}" for i in range(1, 29) if f"V{i}" in alerts_view.columns]
if show_all_features:
    display_columns = base_columns + feature_columns
else:
    display_columns = base_columns

st.caption(f"Menampilkan {min(len(alerts_view), max_rows):,} dari {len(alerts_view):,} alert setelah filter.")
if alerts_view.empty:
    st.info("Tidak ada transaksi yang memenuhi threshold dan filter saat ini.")
else:
    st.dataframe(
        alerts_view[display_columns].head(max_rows).rename(columns={"row_id": "ID Transaksi", "HourOfDay": "Jam"}),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "Probabilitas Fraud": st.column_config.ProgressColumn(
                "Probabilitas Fraud", min_value=0, max_value=1, format="%.2f"
            ),
        },
    )
    csv_alert = alerts_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh antrean alert (CSV)", data=csv_alert,
        file_name="fraud_alert_queue_kelompok04.csv", mime="text/csv",
    )

# ------------------------------------------------------------
# Analisis nominal transaksi (pertanyaan turunan M11)
# ------------------------------------------------------------
st.divider()
st.subheader("Perbandingan Distribusi Nominal Transaksi (Amount)")
st.html("<p class='section-note'>Perbandingan nominal transaksi sah dan fraud berdasarkan label aktual pada data uji.</p>")
amount_df = df[["Amount", "Class"]].copy()
amount_df["Kelas aktual"] = np.where(amount_df["Class"] == 1, "Fraud", "Normal")
fig_amount = px.box(
    amount_df, x="Kelas aktual", y="Amount", color="Kelas aktual",
    points=False,
    color_discrete_map={"Normal": BLUE, "Fraud": ORANGE},
)
fig_amount.update_layout(
    height=360, margin=dict(l=10, r=10, t=10, b=10),
    paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
    yaxis_title="Nominal transaksi (Amount)", xaxis_title="",
    font=dict(color=INK),
)
apply_plot_theme(fig_amount)
st.plotly_chart(fig_amount, use_container_width=True)

st.caption(
    "Catatan: dashboard ini mengevaluasi prediksi pada data uji yang diekspor dari pipeline Kelompok 04. "
    "Threshold mengubah klasifikasi dan jumlah alert; label aktual dipakai untuk menghitung metrik evaluasi, "
    "bukan sebagai input prediksi operasional."
)
