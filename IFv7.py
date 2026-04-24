import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from scipy import stats as sp_stats

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.metrics import r2_score

import statsmodels.api as sm

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import lingam
    HAS_LINGAM = True
except Exception:
    HAS_LINGAM = False

try:
    import graphviz
    HAS_GRAPHVIZ = True
except Exception:
    HAS_GRAPHVIZ = False


# =============================================================
# 0. Constantes y etiquetas de UI
# =============================================================
LANG = {
    "es": {
        "title": "Plataforma de Análisis de Indicadores Financieros",
        "subtitle": "Aplicación dedicada al análisis mensual de Indicadores Financieros reportados a CONSUCOOP.",
        "upload": "Arrastre y suelte un archivo CSV o Excel",
        "loaded": "¡Archivo cargado correctamente!",
        "nav_label": "📊 Sección",
        "tab_panel": "Panel",
        "tab_overview": "Resumen de datos",
        "tab_ts": "Análisis de series de tiempo",
        "tab_anom": "Detección de anomalías",
        "tab_lingam": "Descubrimiento causal (LiNGAM)",
        "tab_ml": "IA predictiva",
        "tab_pearls": "Salud PEARLS",
        "records": "Registros",
        "indicators": "Indicadores",
        "coops": "Cooperativas",
        "period": "Período",
        "select_coops": "Seleccione cooperativas (máx. 3)",
        "select_indicator": "Seleccione un indicador",
        "ma_window": "Ventana de media móvil",
        "zero_as_na": "Tratar el valor 0 como faltante (recomendado)",
        "coverage_threshold": "Cobertura mínima de datos por cooperativa (%)",
        "year_range": "Rango de años a analizar",
        "target_var": "Variable objetivo",
        "explanatory_vars": "Variables explicativas",
        "holdout_ratio": "Proporción de la cola de la serie usada para validación",
        "run_models": "Construir y comparar modelos",
        "warn_need_coop": "No se encontró la columna de cooperativa.",
        "warn_need_year_mes": "Se requieren las columnas 'año' y 'mes'.",
        "data_period_overall": "Todos los datos (después de integrar hojas)",
    },
}

st.set_page_config(page_title="Indicador Financiero Analytics", layout="wide")

L = LANG["es"]

st.title(L["title"])
st.markdown(L["subtitle"])
st.caption("Indicador Financiero · IFv6 (sin LLM local; sólo ML y cálculo clásico)")

MES_MAP = {
    'enero': 1, 'febrero': 2, 'marzo': 3, 'abril': 4, 'mayo': 5, 'junio': 6,
    'julio': 7, 'agosto': 8, 'septiembre': 9, 'septiembte': 9,
    'octubre': 10, 'noviembre': 11, 'diciembre': 12,
}

COLUMN_BLACKLIST = {'n°', 'no', '#', 'num', 'número'}

COOP_NAME_TYPOS = {
    'Limitadan': 'Limitada',
    'Limitad,': 'Limitada',
    'Limitada,': 'Limitada',
    'septiembte': 'septiembre',
}


# =============================================================
# 1. Utilidades de normalización y preprocesamiento
# =============================================================
def _canonical_key(name: str) -> str:
    """Clave para identificar el mismo nombre de cooperativa."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize('NFKD', name)
    s = s.encode('ascii', 'ignore').decode('ascii')
    s = s.lower()
    s = re.sub(r'[^\w\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def normalize_coop_name(name: str) -> str:
    """Unifica las variantes en la escritura del nombre de cooperativa."""
    if not isinstance(name, str):
        return name
    cleaned = re.split(r'\s*en aplicación', name, flags=re.IGNORECASE)[0]
    for wrong, right in COOP_NAME_TYPOS.items():
        cleaned = cleaned.replace(wrong, right)
    cleaned = cleaned.strip().rstrip(',').rstrip('.').strip()
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned


@st.cache_data(show_spinner=False)
def unify_coop_names(df: pd.DataFrame, coop_col: str) -> pd.DataFrame:
    """Agrupa por la misma clave (ignorando mayúsculas/minúsculas y símbolos)
    y unifica con la grafía más frecuente.
    """
    if coop_col not in df.columns:
        return df

    out = df.copy()
    out[coop_col] = out[coop_col].apply(normalize_coop_name)

    canonical_to_rep = {}
    counts = out[coop_col].value_counts()
    for name, cnt in counts.items():
        k = _canonical_key(name)
        if not k:
            continue
        if k not in canonical_to_rep or cnt > canonical_to_rep[k][1]:
            canonical_to_rep[k] = (name, cnt)

    def _unify(x):
        if not isinstance(x, str):
            return x
        k = _canonical_key(x)
        if k in canonical_to_rep:
            return canonical_to_rep[k][0]
        return x
    out[coop_col] = out[coop_col].apply(_unify)
    return out


# =============================================================
# 2. Carga de datos
# =============================================================
@st.cache_data(show_spinner="Cargando datos...")
def load_data(file) -> tuple:
    """Carga un Excel/CSV con el formato de CONSUCOOP, lo formatea y lo devuelve."""
    report = {
        'sheets_used': [],
        'sheets_skipped': [],
        'sheets_tiny_dropped': [],
        'duplicate_rows_dropped': 0,
    }

    if file.name.endswith('.csv'):
        df = pd.read_csv(file)
        df.columns = [str(c).strip().lower() for c in df.columns]
        report['sheets_used'].append(('(csv)', len(df)))
        return df, report

    xls_dict = pd.read_excel(file, sheet_name=None, header=None)
    dfs = []
    for sheet_name, df_sheet in xls_dict.items():
        df_sheet = df_sheet.dropna(how='all', axis=0).dropna(how='all', axis=1).reset_index(drop=True)
        if df_sheet.empty:
            report['sheets_skipped'].append((sheet_name, 'empty'))
            continue

        header_idx = -1
        for idx, row in df_sheet.iterrows():
            row_str = " ".join([str(v).lower() for v in row.values])
            if 'año' in row_str and 'mes' in row_str:
                header_idx = idx
                break
            if 'nombre de cooperativa' in row_str:
                header_idx = idx
                break
        if header_idx == -1:
            report['sheets_skipped'].append((sheet_name, 'no header found'))
            continue

        df_sheet.columns = df_sheet.iloc[header_idx]
        df_sheet = df_sheet.iloc[header_idx + 1:].copy()
        df_sheet = df_sheet.dropna(how='all', axis=0)

        new_cols = []
        for i, c in enumerate(df_sheet.columns):
            if pd.isna(c) or str(c).strip() == '':
                new_cols.append(f"unnamed_{i}")
            else:
                new_cols.append(str(c).strip().lower())
        df_sheet.columns = new_cols
        df_sheet = df_sheet.loc[:, ~df_sheet.columns.duplicated()]

        if 'año' not in new_cols or 'mes' not in new_cols:
            report['sheets_skipped'].append((sheet_name, 'missing año/mes'))
            continue

        if len(df_sheet) < 5:
            report['sheets_tiny_dropped'].append((sheet_name, len(df_sheet)))
            continue

        df_sheet['__sheet__'] = sheet_name
        dfs.append(df_sheet)
        report['sheets_used'].append((sheet_name, len(df_sheet)))

    if not dfs:
        return pd.DataFrame(), report

    df = pd.concat(dfs, ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()]

    for col in df.columns:
        if col == '__sheet__':
            continue
        if df[col].dtype == 'object':
            converted = pd.to_numeric(df[col], errors='coerce')
            if not converted.isna().all():
                df[col] = converted

    if 'mes' in df.columns:
        df['mes'] = df['mes'].apply(lambda x: x.strip() if isinstance(x, str) else x)
    if 'año' in df.columns:
        df['año'] = pd.to_numeric(df['año'], errors='coerce')

    key_cols = [c for c in ['nombre de cooperativa', 'año', 'mes'] if c in df.columns]
    if len(key_cols) == 3:
        before = len(df)
        df = df.drop_duplicates(subset=key_cols, keep='last').reset_index(drop=True)
        report['duplicate_rows_dropped'] = before - len(df)

    return df, report


@st.cache_data(show_spinner=False)
def add_time_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte año/mes a numérico y crea las columnas time_sort / date.

    IFv5: cacheado para evitar recomputación en cada rerun de Streamlit.
    """
    if 'año' not in df.columns or 'mes' not in df.columns:
        return df
    out = df.copy()
    out['año_num'] = pd.to_numeric(out['año'], errors='coerce')

    def parse_mes(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float)):
            try:
                return int(x)
            except Exception:
                return np.nan
        return MES_MAP.get(str(x).lower().strip(), np.nan)

    out['mes_num'] = out['mes'].apply(parse_mes)
    out = out.dropna(subset=['año_num', 'mes_num'])
    out['año_num'] = out['año_num'].astype(int)
    out['mes_num'] = out['mes_num'].astype(int)
    out['time_sort'] = out['año_num'] * 100 + out['mes_num']
    out['date'] = pd.to_datetime(
        out['año_num'].astype(str) + '-' + out['mes_num'].astype(str) + '-01',
        errors='coerce'
    )
    return out


@st.cache_data(show_spinner=False)
def merge_autosuficiencia(df: pd.DataFrame) -> pd.DataFrame:
    """Unifica las variantes de la columna de autosuficiencia operativa.

    """
    out = df.copy()
    cols = out.columns
    correct = 'autosuficiencia operativa'
    typo = 'autosuficencia operativa'
    if correct in cols and typo in cols:
        n_correct = out[correct].notna().sum()
        n_typo = out[typo].notna().sum()
        if n_typo > n_correct:
            out['autosuficiencia_merged'] = out[typo].fillna(out[correct])
        else:
            out['autosuficiencia_merged'] = out[correct].fillna(out[typo])
    elif correct in cols:
        out['autosuficiencia_merged'] = out[correct]
    elif typo in cols:
        out['autosuficiencia_merged'] = out[typo]
    return out


def get_latest_per_coop(df: pd.DataFrame, coop_col: str) -> pd.DataFrame:
    """Devuelve los datos del mes más reciente de cada cooperativa."""
    if 'date' in df.columns and df['date'].notna().any():
        return (df.dropna(subset=['date'])
                  .sort_values([coop_col, 'date'])
                  .groupby(coop_col).last())
    return df.groupby(coop_col).mean(numeric_only=True)


def show_data_period(df_subset: pd.DataFrame, label: str = None):
    if label is None:
        label = "Período de datos de este análisis"
    if 'date' not in df_subset.columns or df_subset['date'].isna().all():
        st.caption(f"**{label}**: sin información de período")
        return
    d_min = df_subset['date'].min()
    d_max = df_subset['date'].max()
    n_months = df_subset['date'].dt.to_period('M').nunique()
    n_rows = len(df_subset)
    suffix = f" ({n_months} meses / {n_rows:,} registros)"
    st.caption(f"**{label}**: {d_min:%Y-%m} ~ {d_max:%Y-%m}" + suffix)


@st.cache_data(show_spinner=False)
def clean_numeric_cols(df: pd.DataFrame, threshold_na: float = 0.95) -> list:
    """Devuelve la lista blanca de columnas numéricas para mostrar en los selectores.
    """
    EXCLUDE_NUM = {'año', 'mes', 'año_num', 'mes_num', 'time_sort'}
    candidates = df.select_dtypes(include=[np.number]).columns.tolist()
    out = []
    for c in candidates:
        lc = str(c).strip().lower()
        if lc in EXCLUDE_NUM:
            continue
        if 'unnamed' in lc:
            continue
        if lc in COLUMN_BLACKLIST:
            continue
        if 'autosuficiencia_merged' in df.columns and lc in ('autosuficiencia operativa', 'autosuficencia operativa'):
            continue
        na_ratio = df[c].isna().mean()
        if na_ratio >= threshold_na:
            continue
        out.append(c)
    return out


def detect_potential_duplicate_coops(df: pd.DataFrame, coop_col: str) -> pd.DataFrame:
    """Detecta pares de nombres de cooperativa todavía similares tras la normalización."""
    names = df[coop_col].dropna().unique()
    groups = defaultdict(list)
    for n in names:
        k = _canonical_key(n)
        if k:
            groups[k].append(n)
    _K_KEY = "Clave normalizada"
    _K_CNT = "N.º"
    _K_VAR = "Variantes"
    rows = []
    for k, variants in groups.items():
        if len(variants) >= 2:
            rows.append({_K_KEY: k, _K_CNT: len(variants), _K_VAR: " / ".join(variants)})
    if not rows:
        return pd.DataFrame(columns=[_K_KEY, _K_CNT, _K_VAR])
    return pd.DataFrame(rows).sort_values(_K_CNT, ascending=False)


# =============================================================
# 2.b Detección simple de cambios bruscos 
# =============================================================
def _zero_to_nan(s: pd.Series) -> pd.Series:
    s = s.copy()
    s.loc[s == 0] = np.nan
    return s


def detect_sharp_changes(
    df: pd.DataFrame,
    coop_col: str,
    indicator: str,
    mode: str = "mom",                 # "mom" = mes a mes, "yoy" = año a año
    pct_threshold: float = 50.0,       # variación en %
    abs_threshold: float = None,       # variación absoluta opcional (en la unidad del indicador)
    min_abs_value: float = 1e-6,       # ignora denominadores demasiado pequeños
    only_recent_months: int = None,    # si se indica, restringe a los últimos N meses
    zero_as_na: bool = True,
) -> pd.DataFrame:
    """Detecta cambios bruscos de un indicador por cooperativa (enfoque simple).

    Ranking se basa en el **valor absoluto del cambio
    absoluto** (no en el % de variación). Esto evita que rebotes desde
    valores casi-cero (p. ej. morosidad pasando de 0.000003 a 0.0005)
    aparezcan como "anomalías" cuando en términos absolutos son
    despreciables. La columna % se conserva como información, pero NO
    se usa como filtro ni para ordenar.

    Los valores que se mantienen constantes producen variación 0 y por
    lo tanto NO se consideran anomalías.

    Returns: DataFrame con columnas [Cooperativa, Fecha, Valor,
        Valor anterior, Variación absoluta, Variación XX (%), Tipo],
        ordenado por |Variación absoluta| descendente.
    """
    if coop_col is None or 'date' not in df.columns or indicator not in df.columns:
        return pd.DataFrame()

    shift_n = 1 if mode == "mom" else 12
    label = "MoM" if mode == "mom" else "YoY"

    # IF v7: el cutoff se calcula UNA sola vez sobre la fecha máxima GLOBAL
    # del dataset (no por cooperativa). Así, "últimos N meses" significa
    # realmente los últimos N meses del dataset, y no los últimos N meses
    # reportados por cada cooperativa. De lo contrario, cooperativas que
    # dejaron de reportar hace años aportan cambios antiguos como si
    # fueran recientes.
    if only_recent_months is not None:
        df_dates = df.dropna(subset=['date'])
        if df_dates.empty:
            return pd.DataFrame()
        global_cutoff = df_dates['date'].max() - pd.DateOffset(months=only_recent_months)
    else:
        global_cutoff = None

    rows = []
    for coop, g in df.dropna(subset=['date']).groupby(coop_col):
        g = g.sort_values('date')[['date', indicator]].copy()
        g[indicator] = pd.to_numeric(g[indicator], errors='coerce')
        if zero_as_na:
            g[indicator] = _zero_to_nan(g[indicator])
        if g[indicator].notna().sum() < shift_n + 2:
            continue

        prev = g[indicator].shift(shift_n)
        diff = g[indicator] - prev
        # variación porcentual sólo informativa (no se usa para filtrar/ordenar)
        denom = prev.abs()
        pct = np.where(denom > min_abs_value, diff / prev * 100, np.nan)
        pct = pd.Series(pct, index=g.index)

        # filtro temporal opcional (IF v7: basado en la fecha máxima global)
        if global_cutoff is not None:
            mask_recent = g['date'] >= global_cutoff
        else:
            mask_recent = pd.Series(True, index=g.index)

        # IF v3: ya no se filtra por umbral porcentual; sólo se exige
        # variación absoluta no nula (excluye casos "siempre constante")
        # y, opcionalmente, un umbral absoluto mínimo.
        flagged = (diff.abs() > 0) & mask_recent
        if abs_threshold is not None:
            flagged = flagged & (diff.abs() >= abs_threshold)

        for i in g.index[flagged]:
            v = g.loc[i, indicator]
            p = prev.loc[i]
            d = diff.loc[i]
            pc = pct.loc[i]
            if pd.isna(v) or pd.isna(p):
                continue
            rows.append({
                "Cooperativa": str(coop),
                "Fecha": g.loc[i, 'date'],
                "Valor": float(v),
                "Valor anterior": float(p),
                "Variación absoluta": round(float(d), 4),
                f"Variación {label} (%)": round(float(pc), 2) if pd.notna(pc) else np.nan,
                "Tipo": label,
            })

    if not rows:
        return pd.DataFrame()

    res = pd.DataFrame(rows)
    # IF v3: ordenar por |Variación absoluta| descendente
    res["__abs__"] = res["Variación absoluta"].abs()
    res = res.sort_values("__abs__", ascending=False).drop(columns="__abs__").reset_index(drop=True)
    return res


# =============================================================
# 2.c Diagnóstico de no-gaussianidad para LiNGAM
# =============================================================
def nongaussianity_diagnosis(df_l: pd.DataFrame) -> dict:
    """Evalúa la no-gaussianidad de cada columna de df_l."""
    per_rows = []
    n = len(df_l)
    if n < 24:
        return {
            "per_var": pd.DataFrame(),
            "overall": "No evaluable",
            "message": "Se requieren al menos 24 observaciones para evaluar la no-gaussianidad.",
        }

    for col in df_l.columns:
        s = pd.to_numeric(df_l[col], errors='coerce').dropna().values
        if len(s) < 20:
            per_rows.append({
                "Variable": col, "Shapiro_p": np.nan, "K2_p": np.nan,
                "Skewness": np.nan, "Kurtosis": np.nan, "Veredicto": "Datos insuficientes",
            })
            continue
        try:
            sw_p = float(sp_stats.shapiro(s).pvalue)
        except Exception:
            sw_p = np.nan
        try:
            k2_p = float(sp_stats.normaltest(s).pvalue)
        except Exception:
            k2_p = np.nan
        try:
            sk = float(sp_stats.skew(s))
        except Exception:
            sk = np.nan
        try:
            kt = float(sp_stats.kurtosis(s))
        except Exception:
            kt = np.nan

        votes = 0
        if not np.isnan(sw_p) and sw_p < 0.05:
            votes += 1
        if not np.isnan(k2_p) and k2_p < 0.05:
            votes += 1
        if votes == 2:
            verd = "No gaussiana"
        elif votes == 1:
            verd = "Débilmente no gaussiana"
        else:
            verd = "Cercana a gaussiana"

        per_rows.append({
            "Variable": col,
            "Shapiro_p": round(sw_p, 4) if not np.isnan(sw_p) else np.nan,
            "K2_p": round(k2_p, 4) if not np.isnan(k2_p) else np.nan,
            "Skewness": round(sk, 3) if not np.isnan(sk) else np.nan,
            "Kurtosis": round(kt, 3) if not np.isnan(kt) else np.nan,
            "Veredicto": verd,
        })

    per = pd.DataFrame(per_rows)
    if per.empty:
        return {"per_var": per, "overall": "No evaluable", "message": "Sin datos suficientes."}

    total = len(per)
    good = (per["Veredicto"] == "No gaussiana").sum()
    weak = (per["Veredicto"] == "Débilmente no gaussiana").sum()
    ratio_good = good / total
    ratio_any = (good + weak) / total

    if ratio_good >= 0.7:
        overall = "OK"
        msg = "Supuesto de no-gaussianidad: cumplido. LiNGAM es aplicable."
    elif ratio_any >= 0.6:
        overall = "Parcial"
        msg = "Supuesto de no-gaussianidad: parcialmente cumplido. Interprete con cautela."
    else:
        overall = "No apto"
        msg = "Supuesto de no-gaussianidad: no cumplido. Los resultados pueden no ser confiables."

    return {"per_var": per, "overall": overall, "message": msg}


# =============================================================
# 2.d LiNGAM compartido entre Panel y pestaña detallada (IF v3)
#     Misma configuración para que ambos grafos coincidan.
# =============================================================
LINGAM_DEFAULT_INDICATORS = [
    'índice de morosidad',
    'índice de capital institucional',
    'rentabilidad activos netos promedio',
    'cobertura obligaciones corto plazo',
    'autosuficiencia_merged',
]
LINGAM_THRESHOLD = 0.15  # fijo
LINGAM_USE_LATEST = True  # último mes por cooperativa


def select_lingam_columns(num_cols: list) -> list:
    cols = [c for c in LINGAM_DEFAULT_INDICATORS if c in num_cols]
    if not cols:
        cols = num_cols[:4]
    return cols


@st.cache_data(show_spinner="Ajustando mapa causal (LiNGAM)...")
def fit_lingam(df: pd.DataFrame, coop_col: str, lingam_cols: list):
    """Ajusta DirectLiNGAM con los mismos datos y devuelve resultados.

    Returns dict con: df_l, diag, adj, order, edges (lista de (src, dst, w)
    con |w|>LINGAM_THRESHOLD), root.
    Si no es posible, devuelve None.

    IFv5: cacheado. Es la optimización con mayor impacto en UX, ya que antes
    se recomputaba en cada rerun desde dos pestañas (Panel y LiNGAM).
    """
    if not HAS_LINGAM or len(lingam_cols) < 2:
        return None

    if LINGAM_USE_LATEST and 'date' in df.columns and coop_col is not None:
        df_t = get_latest_per_coop(df, coop_col).reset_index()
    else:
        df_t = df.copy()

    df_l = df_t[lingam_cols].apply(pd.to_numeric, errors='coerce').dropna()
    if len(df_l) < 20:
        return {
            "df_l": df_l, "diag": None, "adj": None, "order": None,
            "edges": [], "root": None, "error": "obs<20",
        }

    diag = nongaussianity_diagnosis(df_l)
    Xs = StandardScaler().fit_transform(df_l)
    model = lingam.DirectLiNGAM()
    model.fit(Xs)
    adj = model.adjacency_matrix_
    order = model.causal_order_
    root = lingam_cols[order[0]]

    edges = []
    for i in range(adj.shape[0]):
        for j in range(adj.shape[1]):
            w = adj[i, j]
            if abs(w) > LINGAM_THRESHOLD:
                edges.append((lingam_cols[j], lingam_cols[i], float(w)))
    edges.sort(key=lambda t: abs(t[2]), reverse=True)

    return {
        "df_l": df_l, "diag": diag, "adj": adj, "order": order,
        "edges": edges, "root": root, "error": None,
    }


def render_lingam_graph(lingam_cols: list, edges: list, diag: dict):
    """Renderiza el grafo LiNGAM (idéntico en Panel y pestaña detallada)."""
    if HAS_GRAPHVIZ:
        dot = graphviz.Digraph()
        dot.attr(rankdir='TD')
        dot.attr('node', shape='box', style='filled,rounded',
                 fillcolor='#f0f2f6', fontname='Helvetica', fontsize='11')
        for lab in lingam_cols:
            disp = lab.replace(" ", "\n") if len(lab) > 15 else lab
            dot.node(lab, disp)
        for src, dst, w in edges:
            col = "#2e86c1" if w > 0 else "#e74c3c"
            dot.edge(src, dst, label=f" {w:.2f} ",
                     color=col, fontcolor=col,
                     penwidth=str(1.0 + abs(w) * 3))
        if diag and diag.get("overall") == "No apto":
            dot.attr(label="Los resultados pueden no ser confiables.",
                     labelloc="t", fontcolor="#c0392b", fontsize="12")
        st.graphviz_chart(dot, use_container_width=False)
    else:
        st.info("Instale `graphviz` para visualizar el grafo causal.")


# =============================================================
# 3. UI de carga de archivo
# =============================================================
uploaded_file = st.file_uploader(L["upload"], type=['csv', 'xlsx'])

if uploaded_file is None:
    st.info("Suelte aquí el archivo Excel de CONSUCOOP en la caja superior.")
    st.stop()

try:
    df_raw, load_report = load_data(uploaded_file)
except Exception as e:
    st.error(f"Error al cargar el archivo: {e}")
    st.stop()

if df_raw.empty:
    st.error("No se encontraron hojas importables.")
    st.stop()

df_raw = merge_autosuficiencia(df_raw)
df = add_time_sort(df_raw)

COOP_COL = 'nombre de cooperativa' if 'nombre de cooperativa' in df.columns else None
if COOP_COL is None:
    cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns.tolist()
                if 'unnamed' not in str(c).lower() and c not in ('date',)]
    COOP_COL = cat_cols[0] if cat_cols else None

if COOP_COL and COOP_COL in df.columns:
    df = unify_coop_names(df, COOP_COL)

st.success(L["loaded"] + f"  {len(df):,} filas × {df.shape[1]} columnas")

num_cols = clean_numeric_cols(df)
cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns.tolist()
            if 'unnamed' not in str(c).lower() and c not in ('date', '__sheet__')]


# =============================================================
# 3.b Indicadores clave del Panel — fijos en IF v3
#     (3 indicadores predefinidos, sin selector lateral).
# =============================================================
KEY_INDICATOR_PATTERNS = [
    ("morosidad",),                # índice de morosidad
    ("activos", "improductivos"),  # activos improductivos
    ("rentabilidad", "activos"),   # rentabilidad activos netos promedio
]
PANEL_WINDOW_MONTHS = 24  # fijo: 2 años (IF v3)


def _pick_key_indicators(cols):
    chosen = []
    for pats in KEY_INDICATOR_PATTERNS:
        for c in cols:
            lc = str(c).lower()
            if all(p.lower() in lc for p in pats) and c not in chosen:
                chosen.append(c)
                break
    return chosen


key_indicators = _pick_key_indicators(num_cols)


# =============================================================
# 3.c Navegación por pestañas
# =============================================================
TAB_KEYS = ["panel", "overview", "ts", "anom", "lingam", "ml", "pearls"]
TAB_LABEL_KEYS = {
    "panel":    "tab_panel",
    "overview": "tab_overview",
    "ts":       "tab_ts",
    "anom":     "tab_anom",
    "lingam":   "tab_lingam",
    "ml":       "tab_ml",
    "pearls":   "tab_pearls",
}

if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = TAB_KEYS[0]
if st.session_state.get("active_tab") not in TAB_KEYS:
    st.session_state["active_tab"] = TAB_KEYS[0]

active_tab = st.radio(
    L["nav_label"],
    options=TAB_KEYS,
    format_func=lambda k: L[TAB_LABEL_KEYS[k]],
    horizontal=True,
    key="active_tab",
)

st.divider()


# =============================================================
# TAB 0: Panel / Dashboard (IF v3)
#   - Sin detección automática pesada de anomalías.
#   - LiNGAM idéntico al de la pestaña detallada.
# =============================================================
if active_tab == "panel":
    st.header("Panel - Indicadores Financieros")
    st.markdown(
        "Resumen ejecutivo. Incluye la tendencia de los indicadores "
        "clave y el mapa causal LiNGAM (idéntico al de la pestaña "
        "detallada)."
    )

    # -------------------------------------------------------------
    # Bloque 1: Indicadores Clave - Tendencia (mediana por mes)
    # -------------------------------------------------------------
    st.subheader("1. Indicadores Clave - Tendencia")
    st.caption(
        f"📊 **Mediana mensual** entre cooperativas (más robusta que el promedio "
        f"frente a valores extremos). Ventana: últimos {PANEL_WINDOW_MONTHS} meses. "
        f"Indicadores fijos: morosidad, activos improductivos, rentabilidad sobre activos."
    )

    if not key_indicators:
        st.info("No se encontraron los indicadores clave esperados en el archivo cargado.")
        trend_summary_rows = []
    else:
        df_trend = df[[COOP_COL, 'date'] + key_indicators].copy()
        df_trend = df_trend.dropna(subset=['date'])
        last_d = df_trend['date'].max()
        first_d = last_d - pd.DateOffset(months=PANEL_WINDOW_MONTHS)
        df_trend = df_trend[df_trend['date'] >= first_d]

        for kc in key_indicators:
            df_trend[kc] = _zero_to_nan(pd.to_numeric(df_trend[kc], errors='coerce'))

        # IF v3: mediana en lugar de media (más robusta a outliers de
        # cooperativas con dificultades extremas)
        monthly_med = df_trend.groupby('date')[key_indicators].median()
        monthly_med = monthly_med.sort_index()

        fig_tr = go.Figure()
        trend_summary_rows = []
        for kc in key_indicators:
            series = monthly_med[kc].dropna()
            if series.empty:
                continue
            fig_tr.add_trace(go.Scatter(x=series.index, y=series.values,
                                         mode='lines+markers', name=kc))
            trend_summary_rows.append({
                "Indicador": kc,
                "Mediana inicial": round(float(series.iloc[0]), 4),
                "Mediana final": round(float(series.iloc[-1]), 4),
                "Cambio absoluto": round(float(series.iloc[-1] - series.iloc[0]), 4),
            })

        if fig_tr.data:
            fig_tr.update_layout(
                height=420, hovermode='x unified',
                yaxis_title="Mediana entre cooperativas",
                xaxis=dict(dtick="M6", tickformat="%Y-%m", tickangle=-45),
                legend=dict(orientation='h', yanchor='bottom', y=1.02),
            )
            st.plotly_chart(fig_tr, use_container_width=True)
        else:
            st.info("No hay datos suficientes para graficar la tendencia.")

    # -------------------------------------------------------------
    # Bloque 2: Mapa Causal (LiNGAM) — IDÉNTICO al de la pestaña detallada
    # -------------------------------------------------------------
    st.subheader("2. Mapa Causal (LiNGAM)")
    st.caption(
        f"Configuración fija: umbral |coef| > {LINGAM_THRESHOLD}, "
        "datos del último mes por cooperativa."
    )

    lingam_panel_info = {"overall": "No evaluable", "top_edges": [], "root": None}
    if not HAS_LINGAM:
        st.warning("La biblioteca lingam no está instalada. Ejecute `pip install lingam`.")
    else:
        panel_lingam_cols = select_lingam_columns(num_cols)
        if len(panel_lingam_cols) < 2:
            st.info("No hay suficientes indicadores disponibles para construir el mapa causal.")
        else:
            try:
                res = fit_lingam(df, COOP_COL, panel_lingam_cols)
                if res is None or res.get("error") == "obs<20":
                    st.warning("Se requieren al menos 20 observaciones válidas para LiNGAM.")
                else:
                    diag = res["diag"]
                    edges = res["edges"]
                    root = res["root"]
                    lingam_panel_info["overall"] = diag["overall"]
                    lingam_panel_info["root"] = root
                    lingam_panel_info["top_edges"] = [
                        {"from": s, "to": d, "weight": round(w, 3)} for s, d, w in edges[:10]
                    ]

                    badge_color = {"OK": "🟢", "Parcial": "🟡", "No apto": "🔴", "No evaluable": "⚪"}
                    st.markdown(
                        f"**Diagnóstico de no-gaussianidad:** "
                        f"{badge_color.get(diag['overall'], '⚪')} **{diag['overall']}** — {diag['message']}"
                    )
                    st.info(
                        f"Posible causa raíz: **{root}** (indicador con mayor influencia sobre los demás)."
                    )

                    render_lingam_graph(panel_lingam_cols, edges, diag)

                    if diag["overall"] == "No apto":
                        st.error("⚠️ Los resultados pueden no ser confiables (no se cumple el supuesto de no-gaussianidad).")
            except Exception as e:
                st.warning(f"No fue posible ajustar LiNGAM: {e}")


# =============================================================
# TAB 1: Resumen de datos
# =============================================================
elif active_tab == "overview":
    st.header("Resumen de datos")
    st.markdown(
        "Resumen de todas las hojas y períodos del Excel cargado. "
        "Revise cuántos años hay y el nivel de faltantes por indicador."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(L["records"], f"{len(df):,}")
    c2.metric(L["indicators"], f"{len(num_cols)}")
    if COOP_COL and COOP_COL in df.columns:
        c3.metric(L["coops"], f"{df[COOP_COL].nunique():,}")
    if 'date' in df.columns and df['date'].notna().any():
        period = f"{df['date'].min():%Y-%m} ~ {df['date'].max():%Y-%m}"
        c4.metric(L["period"], period)

    show_data_period(df, L["data_period_overall"])

    with st.expander("🔍 Resumen de calidad de datos", expanded=True):
        q1, q2, q3 = st.columns(3)
        q1.metric("Filas duplicadas eliminadas",
                  f"{load_report['duplicate_rows_dropped']:,}")
        q2.metric("Hojas importadas",
                  f"{len(load_report['sheets_used'])}")
        q3.metric("Hojas omitidas",
                  f"{len(load_report['sheets_skipped']) + len(load_report['sheets_tiny_dropped'])}")

        if load_report['sheets_tiny_dropped']:
            st.markdown("**Hojas excluidas por pocas filas** (probablemente auxiliares)")
            tiny_df = pd.DataFrame(load_report['sheets_tiny_dropped'], columns=["Hoja", "Filas"])
            st.dataframe(tiny_df, use_container_width=True)

        if load_report['sheets_skipped']:
            with st.expander("Hojas omitidas al detectar encabezados"):
                skip_df = pd.DataFrame(load_report['sheets_skipped'], columns=["Hoja", "Motivo"])
                st.dataframe(skip_df, use_container_width=True)

        if COOP_COL:
            dup_df = detect_potential_duplicate_coops(df, COOP_COL)
            st.markdown(
                "**Nombres de cooperativas similares que quedan después de la normalización** (para revisión)"
            )
            if dup_df.empty:
                st.success("No se detectaron nombres similares.")
            else:
                st.dataframe(dup_df, use_container_width=True)

    if 'año_num' in df.columns:
        year_counts = df.groupby('año_num').size().reset_index(name="Registros")
        year_counts.columns = ["Año", "Registros"]
        st.markdown("#### Registros por año")
        st.bar_chart(year_counts.set_index("Año"))

    st.markdown("#### Vista previa (primeras 50 filas)")
    preview_cols = [c for c in df.columns if c != '__sheet__']
    st.dataframe(df[preview_cols].head(50), use_container_width=True)

    with st.expander("Estadísticas descriptivas por indicador"):
        st.dataframe(df[num_cols].describe().T, use_container_width=True)

    with st.expander("Estado de valores faltantes"):
        miss = df[num_cols].isna().mean().sort_values(ascending=False) * 100
        st.dataframe(miss.to_frame("Faltantes (%)").round(2), use_container_width=True)


# =============================================================
# TAB 2: Análisis de series de tiempo (IF v3 — simplificada)
#   - 1 indicador, 3 cooperativas máx.
#   - Media móvil: 3 ó 12 meses (radio).
#   - Sin YoY, sin normalización.
# =============================================================
elif active_tab == "ts":
    st.header("Análisis de series de tiempo (por cooperativa)")
    st.markdown(
        "Muestra la evolución mensual de un indicador para hasta 3 cooperativas.\n\n"
        "- **Real (puntos)**: valor mensual real. Los meses faltantes no se pintan.\n"
        "- **Media móvil (línea)**: promedio de los últimos N meses (3 ó 12).\n\n"
        "Los ceros por falta de reporte se tratan como faltantes para evitar caídas espurias."
    )

    if 'date' not in df.columns or df['date'].isna().all():
        st.warning(L["warn_need_year_mes"])
    elif COOP_COL is None:
        st.warning(L["warn_need_coop"])
    else:
        if 'año_num' in df.columns:
            available_years = sorted(df['año_num'].dropna().unique().tolist())
            year_range = st.slider(
                L["year_range"],
                min_value=int(min(available_years)),
                max_value=int(max(available_years)),
                value=(int(min(available_years)), int(max(available_years))),
                key="ts_year_range",
            )
            df_filtered = df[(df['año_num'] >= year_range[0]) & (df['año_num'] <= year_range[1])]
        else:
            df_filtered = df

        show_data_period(df_filtered, "Período analizado en la serie temporal")

        # --- indicador por defecto: morosidad ---
        def _pick_default_indicator(cols):
            for kw in ["índice de morosidad", "indice de morosidad", "morosidad"]:
                for c in cols:
                    if kw.lower() in str(c).lower():
                        return c
            return cols[0] if cols else None

        default_indicator = _pick_default_indicator(num_cols)
        default_idx = num_cols.index(default_indicator) if default_indicator in num_cols else 0

        # --- opciones (simplificadas) ---
        opt_c1, opt_c2 = st.columns(2)
        with opt_c1:
            zero_as_missing = st.checkbox(
                L["zero_as_na"],
                value=True,
                key="ts_zero_as_na",
                help="Excluye los meses cuyo valor es 0 por falta de reporte. Recomendado para tasas.",
            )
        with opt_c2:
            coverage_threshold = st.slider(
                L["coverage_threshold"],
                min_value=0, max_value=100, value=50, step=5,
                key="ts_coverage",
                help="Oculta las cooperativas con alta tasa de faltantes en el indicador seleccionado.",
            )

        # --- selección de indicador (1 solo) ---
        selected_indicator = st.selectbox(
            L["select_indicator"],
            num_cols,
            index=default_idx,
            key="ts_ind",
        )

        # --- limitar el listado de cooperativas en función de la cobertura ---
        def _cleaned_series(series: pd.Series) -> pd.Series:
            s = pd.to_numeric(series, errors='coerce')
            if zero_as_missing:
                s = s.where(s != 0)
            return s

        clean = _cleaned_series(df_filtered[selected_indicator])
        tmp = df_filtered[[COOP_COL]].assign(v=clean)
        coverage_s = tmp.groupby(COOP_COL)['v'].apply(
            lambda x: x.notna().sum() / max(len(x), 1) * 100
        )

        if coverage_s.empty:
            eligible_coops = sorted(df_filtered[COOP_COL].dropna().unique().tolist())
        else:
            eligible_coops = sorted(
                coverage_s[coverage_s >= coverage_threshold].index.tolist()
            )
            if not eligible_coops:
                eligible_coops = sorted(coverage_s.index.tolist())
                st.info(
                    f"Ninguna cooperativa alcanza el umbral ({coverage_threshold}%); "
                    "se muestran todas sin filtrar."
                )

        # --- cooperativa por defecto: Elga ---
        def _pick_default_coops(coops):
            elga = [c for c in coops if "elga" in str(c).lower()]
            if elga:
                return elga[:1]
            return coops[:1] if coops else []

        default_coops = _pick_default_coops(eligible_coops)

        def _coop_label(c):
            if c in coverage_s.index:
                return f"{c}  (cob. {coverage_s[c]:.0f}%)"
            return str(c)

        left, right = st.columns([2, 1])
        with left:
            selected_coops = st.multiselect(
                L["select_coops"],
                eligible_coops,
                default=default_coops,
                max_selections=3,
                format_func=_coop_label,
                key="ts_coops",
            )
        with right:
            st.caption(
                f"Cooperativas con cobertura ≥ {coverage_threshold}%: "
                f"**{len(eligible_coops)}**"
            )

        # --- ventana de media móvil: 3 ó 12 meses ---
        ma_window = st.radio(
            L["ma_window"],
            options=[3, 12],
            index=0,
            horizontal=True,
            format_func=lambda n: f"{n} meses",
            key="ts_ma",
        )

        PALETTE = px.colors.qualitative.Safe

        if selected_coops and selected_indicator:
            df_ts = df_filtered[df_filtered[COOP_COL].isin(selected_coops)].copy()
            df_ts = df_ts.sort_values('date')

            ind = selected_indicator
            st.markdown(f"#### {ind}")
            fig = go.Figure()
            for ci, coop in enumerate(selected_coops):
                color = PALETTE[ci % len(PALETTE)]
                sub_df = df_ts[df_ts[COOP_COL] == coop][['date', ind]].copy()
                sub_df[ind] = _cleaned_series(sub_df[ind])
                sub = (sub_df.groupby('date')[ind].mean()
                       .reset_index().sort_values('date')
                       .dropna(subset=[ind]))
                if sub.empty:
                    continue

                date_range = pd.date_range(
                    start=sub['date'].min(),
                    end=sub['date'].max(),
                    freq='MS'
                )
                sub = sub.set_index('date').reindex(date_range).rename_axis('date').reset_index()

                y = sub[ind].astype(float)
                y_ma = y.rolling(ma_window, min_periods=ma_window).mean()

                fig.add_trace(go.Scatter(
                    x=sub['date'], y=y, mode='markers',
                    name=f"{coop} (real)", opacity=0.45,
                    marker=dict(size=5, color=color),
                    legendgroup=coop,
                    connectgaps=False,
                ))
                fig.add_trace(go.Scatter(
                    x=sub['date'], y=y_ma, mode='lines',
                    name=f"{coop} (MA {ma_window}M)",
                    line=dict(color=color),
                    legendgroup=coop,
                    connectgaps=False,
                ))

            fig.update_layout(
                height=450,
                hovermode='x unified',
                yaxis_title=ind,
                xaxis=dict(
                    dtick="M6",
                    tickformat="%Y-%m",
                    tickangle=-45,
                ),
                legend=dict(
                    orientation='h', yanchor='bottom', y=1.02,
                    font=dict(size=10),
                ),
                margin=dict(b=80),
            )
            st.plotly_chart(fig, use_container_width=True)


# =============================================================
# TAB 3: Detección de anomalías (IF v3 — enfoque simple)
#   - Sólo cambios bruscos (MoM o YoY).
#   - Se ejecuta SÓLO al pulsar "Calcular".
#   - Los valores constantes (variación = 0) NO se marcan.
# =============================================================
elif active_tab == "anom":
    st.header("Detección de anomalías (cambios bruscos)")
    st.markdown(
        "Esta versión simplificada detecta **cambios bruscos** "
        "de un indicador respecto al mes anterior (MoM) o al mismo mes del "
        "año anterior (YoY).\n\n"
        "- Se analizan los **últimos 3 meses** y se muestran los **10 cambios "
        "con mayor variación absoluta** (sin importar si es subida o bajada).\n"
        "- El ranking se basa en **|variación absoluta|**, no en %, para "
        "evitar que rebotes desde valores casi-cero (p. ej. morosidad pasando "
        "de 0.000003 a 0.0005) aparezcan como anomalías cuando en magnitud "
        "real son irrelevantes.\n"
        "- Los indicadores que se mantienen constantes (variación = 0) "
        "**no se marcan**.\n"
        "- El cálculo se ejecuta sólo al pulsar **Calcular**."
    )

    if COOP_COL is None or 'date' not in df.columns:
        st.warning("Se requiere la columna de cooperativa y la columna temporal (año/mes).")
    else:
        c1, c2 = st.columns(2)
        with c1:
            def _pick_default_anom_indicator(cols):
                for kw in ["morosidad"]:
                    for c in cols:
                        if kw in str(c).lower():
                            return c
                return cols[0] if cols else None
            _def = _pick_default_anom_indicator(num_cols)
            _idx = num_cols.index(_def) if _def in num_cols else 0
            anom_ind = st.selectbox(
                "Indicador a monitorear",
                num_cols,
                index=_idx,
                key="anom_ind",
            )
        with c2:
            anom_mode = st.radio(
                "Tipo de variación",
                options=["mom", "yoy"],
                format_func=lambda m: "Mes a mes (MoM)" if m == "mom" else "Año a año (YoY)",
                horizontal=True,
                key="anom_mode",
            )

        anom_zero_na = st.checkbox(
            "Tratar 0 como faltante",
            value=True,
            key="anom_zna",
        )

        st.caption(
            "🔎 Se analizan **sólo los últimos 3 meses** y se muestran los "
            "**10 cambios con mayor variación absoluta** (subidas o bajadas). "
            "El ranking NO usa el % de variación, para evitar que rebotes desde "
            "valores casi-cero (p. ej. morosidad 0.000003 → 0.0005) aparezcan "
            "como anomalías cuando son insignificantes en magnitud."
        )

        run = st.button("🔎 Calcular cambios bruscos", key="anom_run")

        # IF v3 fix: guardar el resultado en session_state para que NO
        # se borre al re-ejecutarse el script (Streamlit re-ejecuta todo
        # en cada interacción y `run` vuelve a False).
        if run:
            with st.spinner("Calculando..."):
                _full = detect_sharp_changes(
                    df=df,
                    coop_col=COOP_COL,
                    indicator=anom_ind,
                    mode=anom_mode,
                    only_recent_months=3,    # IF v3: fijo a 3 meses
                    zero_as_na=anom_zero_na,
                )
            # IF v3: limitar a los 10 cambios absolutos más grandes
            _full = _full.head(10) if not _full.empty else _full
            st.session_state["anom_result"] = _full
            st.session_state["anom_meta"] = {
                "indicator": anom_ind,
                "mode": anom_mode,
                "zero_na": anom_zero_na,
            }

        # Recuperar resultado guardado (si existe)
        res_df = st.session_state.get("anom_result")
        meta = st.session_state.get("anom_meta")

        if res_df is None:
            st.info("Pulse «Calcular cambios bruscos» para ejecutar el análisis.")
        elif res_df.empty:
            st.success(
                "No se detectaron cambios en los últimos 3 meses para este indicador."
            )
        else:
            st.success(
                f"Top {len(res_df)} cambios con mayor variación absoluta "
                f"(últimos 3 meses):"
            )
            _show = res_df.copy()
            _show["Fecha"] = pd.to_datetime(_show["Fecha"]).dt.strftime("%Y-%m")
            st.dataframe(_show, use_container_width=True, hide_index=True)

            # IFv5 · Revisión: se eliminó el gráfico de la «cooperativa con
            # más alertas» porque no permitía elegir qué cooperativa mostrar
            # y podía inducir a error. La tabla superior basta para detectar
            # los cambios bruscos; el análisis por cooperativa debe hacerse
            # en la pestaña «Análisis de series de tiempo».
            #
            # IF v3: el comentario con Gemma 4 se eliminó de esta sección
            # porque tendía a interpretar erróneamente las variaciones %
            # extremas desde valores casi-cero. La interpretación queda
            # a juicio humano.


# =============================================================
# TAB 4: Descubrimiento causal LiNGAM
#   - IFv5: selección libre de indicadores (multiselect).
#     Los defaults coinciden con los usados por el Panel.
#   - Umbral fijo 0.15.
#   - Sólo último mes por cooperativa.
#   - Con la selección por defecto, el grafo es IDÉNTICO al del Panel.
# =============================================================
elif active_tab == "lingam":
    st.header("Descubrimiento causal (DirectLiNGAM)")
    st.markdown(
        "Estima la **dirección y la fuerza de las relaciones causales** entre los indicadores seleccionados.\n\n"
        "- Flechas azules = causalidad positiva; flechas rojas = causalidad negativa.\n"
        "- Grosor / valor de la flecha = intensidad de la relación causal.\n\n"
        f"**Configuración fija:** umbral |coef| > {LINGAM_THRESHOLD}, "
        "datos del último mes por cooperativa. Con la selección por defecto, "
        "el grafo coincide con el del Panel."
    )

    if not HAS_LINGAM:
        st.error("La biblioteca lingam no está instalada. Ejecute `pip install lingam`.")
    else:
        # IFv5 · Revisión: permitir seleccionar libremente los indicadores
        # (como en IFv2), manteniendo los defaults actuales (= los del Panel).
        lingam_defaults = select_lingam_columns(num_cols)
        lingam_cols = st.multiselect(
            "Indicadores para el análisis causal",
            num_cols,
            default=lingam_defaults,
            key="lingam_cols_v5",
            help=(
                "Los indicadores marcados por defecto son los utilizados por el "
                "Panel. Puede añadir o quitar indicadores libremente."
            ),
        )

        if len(lingam_cols) < 2:
            st.warning("Seleccione al menos dos indicadores para ejecutar LiNGAM.")
        else:
            res = fit_lingam(df, COOP_COL, lingam_cols)
            if res is None or res.get("error") == "obs<20":
                st.warning("Se requieren al menos 20 observaciones válidas.")
            else:
                df_l = res["df_l"]
                diag = res["diag"]
                edges = res["edges"]
                root = res["root"]

                st.caption(f"Observaciones válidas: {len(df_l)}")

                badge_color = {"OK": "🟢", "Parcial": "🟡",
                               "No apto": "🔴", "No evaluable": "⚪"}
                st.markdown(
                    f"**Diagnóstico de no-gaussianidad:** "
                    f"{badge_color.get(diag['overall'], '⚪')} **{diag['overall']}** — {diag['message']}"
                )
                with st.expander("Detalle por variable (Shapiro-Wilk, D'Agostino K², skewness, kurtosis)"):
                    if diag["per_var"].empty:
                        st.info("Sin datos suficientes.")
                    else:
                        st.dataframe(diag["per_var"], use_container_width=True, hide_index=True)
                if diag["overall"] == "No apto":
                    st.error("⚠️ Los resultados pueden no ser confiables (no se cumple el supuesto de no-gaussianidad).")

                st.info(
                    f"Posible causa raíz: **{root}** (indicador con mayor influencia sobre los demás)."
                )

                render_lingam_graph(lingam_cols, edges, diag)


# =============================================================
# TAB 5: IA predictiva (mantenida con holdout temporal)
# =============================================================
elif active_tab == "ml":
    st.header("IA de predicción (comparación de múltiples modelos)")
    st.markdown(
        "Compara con varios modelos de aprendizaje automático qué tan bien puede predecirse "
        "un indicador (variable objetivo) a partir de otros (variables explicativas).\n\n"
        "Se usa un **holdout temporal** basado en fechas (no aleatorio) para evitar la fuga "
        "de información futura."
    )

    with st.expander("📖 ¿Cómo interpretar el R² (coeficiente de determinación)?", expanded=False):
        st.markdown(
            "El **R²** mide qué proporción de la variación de la variable objetivo es "
            "explicada por las variables predictoras. Su rango va de −∞ a 1.\n\n"
            "| R² | Interpretación |\n"
            "|---|---|\n"
            "| **≥ 0.9** | Precisión muy alta |\n"
            "| **0.7 – 0.9** | Útil en la práctica |\n"
            "| **0.5 – 0.7** | Precisión moderada (interpretar con cautela) |\n"
            "| **0.4 – 0.5** | Precisión baja (sólo orientativo) |\n"
            "| **< 0.4** | **Precisión insuficiente** — el modelo no es confiable para predicción |\n"
            "| **≤ 0** | Peor que predecir la media; el modelo no aporta información |\n\n"
            "⚠️ **Si el mejor modelo tiene R² < 0.4**, los resultados (incluida la "
            "importancia de variables) deben tomarse sólo como exploratorios. "
            "Posibles causas: variables predictoras insuficientes, relación no lineal "
            "compleja, alta variabilidad entre cooperativas o datos faltantes.\n\n"
            "*Nota:* en datos socioeconómicos y financieros con mucha heterogeneidad, "
            "valores de R² entre 0.3 y 0.5 a veces son aceptables para identificar "
            "**tendencias generales**, pero no para predicción individual."
        )

    show_data_period(df, "IA de predicción: se entrena con todos los datos (la cola se usa para validación)")

    def _pick_target_default(cols):
        for kw in ["índice de morosidad", "indice de morosidad", "morosidad"]:
            for c in cols:
                if kw.lower() in str(c).lower():
                    return c
        return cols[0] if cols else None

    _default_target = _pick_target_default(num_cols)
    _target_index = num_cols.index(_default_target) if _default_target in num_cols else 0
    target = st.selectbox(L["target_var"], num_cols, index=_target_index, key="ml_tgt")

    _feat_keywords = [
        ("suficiencia", "provisión"),
        ("activos", "improductivos"),
        ("límite", "un solo deudor"),
        ("concentración", "grupo familiar"),
        ("créditos", "desarrolladores"),
    ]

    def _match_feature(cols, target_col, kwpair):
        kw1, kw2 = kwpair
        for c in cols:
            if c == target_col:
                continue
            lc = str(c).lower()
            if kw1.lower() in lc and kw2.lower() in lc:
                return c
        return None

    _default_feats = []
    for kwpair in _feat_keywords:
        match = _match_feature(num_cols, target, kwpair)
        if match and match not in _default_feats:
            _default_feats.append(match)

    _feat_options = [c for c in num_cols if c != target]
    if not _default_feats:
        _default_feats = _feat_options[:5]

    feats = st.multiselect(
        L["explanatory_vars"],
        _feat_options,
        default=_default_feats,
        key="ml_feats",
    )
    test_ratio = st.slider(L["holdout_ratio"], 0.1, 0.4, 0.2, 0.05)

    if st.button(L["run_models"], key="ml_run"):
        needed_cols = feats + [target]
        if 'date' in df.columns:
            df_ml = df[needed_cols + ['date']].dropna().sort_values('date').reset_index(drop=True)
        else:
            df_ml = df[needed_cols].dropna().reset_index(drop=True)

        if len(df_ml) < 20:
            st.warning("Datos insuficientes (mínimo 20 observaciones).")
        else:
            if 'date' in df_ml.columns:
                quantile_date = df_ml['date'].quantile(1 - test_ratio)
                train_df = df_ml[df_ml['date'] <= quantile_date]
                test_df = df_ml[df_ml['date'] > quantile_date]
                if len(test_df) < 5:
                    cut = int(len(df_ml) * (1 - test_ratio))
                    train_df = df_ml.iloc[:cut]
                    test_df = df_ml.iloc[cut:]
                st.caption(
                    f"Entrenamiento: {len(train_df):,} obs. (hasta {train_df['date'].max():%Y-%m}) / "
                    f"Validación: {len(test_df):,} obs. (desde {test_df['date'].min():%Y-%m})"
                )
            else:
                cut = int(len(df_ml) * (1 - test_ratio))
                train_df = df_ml.iloc[:cut]
                test_df = df_ml.iloc[cut:]
                st.caption(
                    f"Entrenamiento: {len(train_df):,} obs. / Validación: {len(test_df):,} obs."
                )

            scaler = StandardScaler()
            Xtr = scaler.fit_transform(train_df[feats])
            Xte = scaler.transform(test_df[feats])
            ytr = train_df[target].values
            yte = test_df[target].values

            models = {
                "Regresión Ridge": Ridge(),
                "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                "SVR": SVR(kernel='rbf'),
            }
            if HAS_XGB:
                models["XGBoost"] = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)

            scores = {}
            trained = {}
            for name, m in models.items():
                m.fit(Xtr, ytr)
                scores[name] = r2_score(yte, m.predict(Xte))
                trained[name] = m

            best_name = max(scores, key=scores.get)
            best = trained[best_name]
            best_r2 = scores[best_name]

            X_sm = sm.add_constant(df_ml[feats])
            ols = sm.OLS(df_ml[target], X_sm).fit()
            sig = [f for f in ols.pvalues.index if f != 'const' and ols.pvalues[f] < 0.05]
            sig_txt = ", ".join(sig) if sig else "ninguna"

            st.info(
                f"**Variables significativas (regresión lineal)**: {sig_txt}\n\n"
                f"**Mejor modelo**: {best_name} (R²={best_r2:.3f})"
            )

            # IF v3: advertencia automática si todos los R² son bajos
            if best_r2 < 0.4:
                st.error(
                    f"⚠️ **Precisión predictiva baja**: el mejor R² es {best_r2:.3f} (< 0.4). "
                    "Los resultados son sólo orientativos y **no deben usarse para predicción individual**. "
                    "Considere agregar más variables explicativas o revisar la calidad de los datos."
                )
            elif best_r2 < 0.7:
                st.warning(
                    f"ℹ️ Precisión moderada (R²={best_r2:.3f}). Útil para identificar tendencias generales, "
                    "pero interprete con cautela."
                )

            st.dataframe(
                pd.DataFrame(
                    sorted(scores.items(), key=lambda x: -x[1]),
                    columns=["Modelo", "R²"],
                ),
                use_container_width=True,
            )

            if hasattr(best, 'feature_importances_'):
                imp = pd.Series(best.feature_importances_, index=feats).sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.barplot(x=imp.values, y=imp.index, palette='viridis', ax=ax)
                ax.set_title("Importancia de variables")
                st.pyplot(fig)
            elif hasattr(best, 'coef_'):
                co = pd.Series(np.abs(best.coef_.flatten()), index=feats).sort_values(ascending=False)
                fig, ax = plt.subplots(figsize=(8, 4))
                sns.barplot(x=co.values, y=co.index, palette='magma', ax=ax)
                ax.set_title("Valor absoluto de los coeficientes")
                st.pyplot(fig)

            with st.expander("Detalle OLS (valores de referencia con todos los datos)"):
                st.text(str(ols.summary()))


# =============================================================
# TAB 6: Salud PEARLS
# =============================================================
elif active_tab == "pearls":
    st.header("Puntaje de solidez PEARLS (combinación de múltiples indicadores)")
    st.markdown(
        "Evalúa la solidez de 6 categorías en una escala de 0 a 100 basándose en el "
        "sistema **PEARLS** del Consejo Mundial de Cooperativas de Ahorro y Crédito (WOCCU).\n\n"
        "Es posible **seleccionar varios indicadores por categoría**; la puntuación de la "
        "categoría es el promedio de los rangos percentiles."
    )

    if COOP_COL is None:
        st.warning("Se requiere la columna de cooperativa.")
    else:
        coop_sel = st.selectbox(
            "Cooperativa objetivo",
            sorted(df[COOP_COL].dropna().unique().tolist()),
            key="p_coop",
        )

        df_means = get_latest_per_coop(df, COOP_COL)[num_cols]

        if 'date' in df.columns and df['date'].notna().any():
            latest_dates = (df.dropna(subset=['date'])
                             .sort_values([COOP_COL, 'date'])
                             .groupby(COOP_COL)['date'].last())
            if coop_sel in latest_dates.index:
                st.caption(
                    f"**Datos usados: mes más reciente de {coop_sel} ({latest_dates[coop_sel]:%Y-%m})**"
                )

        pearls_keys = {
            "P (Protección)": ["provisión", "protección", "provision"],
            "E (Estructura financiera)": ["capital institucional", "estructura"],
            "A (Calidad de activos)": ["improductivos", "morosidad"],
            "R (Rentabilidad)": ["rentabilidad", "autosuficiencia"],
            "L (Liquidez)": ["cobertura", "liquidez"],
            "S (Señales de crecimiento / Eficiencia)": ["patrimonio comprometido", "eficiencia", "crecimiento", "solvencia"],
        }
        lb_hints = ('morosidad', 'improductivos', 'riesgo', 'comprometido')

        cols = st.columns(3) + st.columns(3)
        selections, lower_is_better = {}, {}
        for i, (p, kws) in enumerate(pearls_keys.items()):
            match = [c for c in num_cols if any(k in c.lower() for k in kws)]
            default_sel = match[:2] if match else []
            with cols[i]:
                st.markdown(f"**{p}**")
                s = st.multiselect(
                    "Indicadores (selección múltiple)",
                    num_cols,
                    default=default_sel,
                    key=f"pearls_sel_{i}",
                )
                lb = st.checkbox(
                    "Menor valor = mejor evaluación",
                    value=any(x in ' '.join(s).lower() for x in lb_hints) if s else False,
                    key=f"pearls_lb_{i}",
                )
                selections[p] = s
                lower_is_better[p] = lb

        if st.button("Calcular puntuación", key="p_run"):
            if coop_sel not in df_means.index:
                st.error("No hay datos.")
            else:
                scores, diag = {}, []
                for p, cols_sel in selections.items():
                    if not cols_sel:
                        scores[p] = None
                        diag.append({"Categoría": p.split()[0], "Indicadores": "(no seleccionado)",
                                     "Puntuación": "—"})
                        continue
                    pcts = []
                    used_cols = []
                    for col in cols_sel:
                        val = df_means.loc[coop_sel, col] if coop_sel in df_means.index else np.nan
                        if pd.isna(val):
                            continue
                        pct = df_means[col].rank(pct=True, method='average').loc[coop_sel] * 100
                        sc = (100 - pct) if lower_is_better[p] else pct
                        if pd.isna(sc):
                            continue
                        pcts.append(sc)
                        used_cols.append(col)
                    if not pcts:
                        scores[p] = None
                        diag.append({"Categoría": p.split()[0], "Indicadores": ", ".join(cols_sel),
                                     "Puntuación": "—"})
                    else:
                        s_score = float(np.mean(pcts))
                        scores[p] = s_score
                        excluded_suffix = (f" (excluidos: {len(cols_sel)-len(used_cols)})"
                                           if len(used_cols) < len(cols_sel) else "")
                        diag.append({
                            "Categoría": p.split()[0],
                            "Indicadores": ", ".join(used_cols) + excluded_suffix,
                            "Puntuación": f"{s_score:.1f}",
                        })

                c1, c2 = st.columns([1, 1.3])
                with c1:
                    labs = list(scores.keys())
                    vals = [scores[k] if scores[k] is not None else None for k in labs]
                    vals_plot = [v if v is not None else 0 for v in vals]
                    fig = go.Figure(go.Scatterpolar(
                        r=vals_plot + [vals_plot[0]],
                        theta=[x.split()[0] for x in labs] + [labs[0].split()[0]],
                        fill='toself', line_color='teal',
                        fillcolor='rgba(0,128,128,0.3)',
                    ))
                    fig.update_layout(
                        polar=dict(radialaxis=dict(range=[0, 100], tickvals=[33, 66, 100])),
                        showlegend=False,
                        title="Radar de solidez (datos insuficientes se muestran como 0)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                with c2:
                    st.dataframe(pd.DataFrame(diag).set_index("Categoría"), use_container_width=True)
