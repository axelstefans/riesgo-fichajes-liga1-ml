# web_streamlit/pages/analisis.py
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_ROOT.parent
ASSETS_DIR = APP_ROOT / "assets"
COMPARISON_DIR = PROJECT_ROOT / "reports" / "final_model_comparison"
RESUMEN_COMPARATIVO_CSV = COMPARISON_DIR / "resumen_comparativo.csv"
RESUMEN_ULT_TEMP_CSV = COMPARISON_DIR / "resumen_ult_temporada.csv"

for p in (PROJECT_ROOT, APP_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from utils.model_io import load_prediction_assets


@st.cache_data(show_spinner=False)
def _load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, sep=";")
        if df.shape[1] == 1:
            df = pd.read_csv(path)
        return df
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_model_assets():
    try:
        model, metadata, _ = load_prediction_assets(ASSETS_DIR)
        return model, metadata
    except Exception:
        return None, {}


def _best_model_by_f1(df_resumen: pd.DataFrame) -> str | None:
    if df_resumen is None or df_resumen.empty:
        return None
    f1_col = "F1-Score" if "F1-Score" in df_resumen.columns else "F1_macro"
    if f1_col not in df_resumen.columns or "Modelo" not in df_resumen.columns:
        return None
    return str(df_resumen.sort_values(f1_col, ascending=False).iloc[0]["Modelo"])


def _feature_importance_df(
    model, feature_order: list[str] | None, top_k: int = 15
) -> pd.DataFrame | None:
    try:
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            final_est = getattr(model, "steps", [[None, model]])[-1][1]
            importances = getattr(final_est, "feature_importances_", None)
        if importances is None:
            return None

        importances = np.asarray(importances).ravel()
        names = (
            feature_order
            if feature_order is not None and len(feature_order) == len(importances)
            else [f"f_{i}" for i in range(len(importances))]
        )
        df = pd.DataFrame({"Variable": names, "Importancia": importances})
        df = (
            df.sort_values("Importancia", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )
        df["Ranking"] = df.index + 1
        return df[["Ranking", "Variable", "Importancia"]]
    except Exception:
        return None


def render():
    st.title("Análisis del modelo")
    st.caption(
        "Panel dinámico alimentado desde los artefactos de producción y reportes de validación."
    )
    st.markdown("---")

    df_resumen = _load_csv(RESUMEN_COMPARATIVO_CSV)
    df_ult = _load_csv(RESUMEN_ULT_TEMP_CSV)
    model, meta = _load_model_assets()
    feature_order = meta.get("features_list") if isinstance(meta, dict) else None

    with st.expander("Estado de artefactos", expanded=False):
        cols = st.columns(4)
        cols[0].write("**resumen_comparativo.csv**")
        if df_resumen is not None:
            cols[0].success("Encontrado")
        else:
            cols[0].warning("No encontrado")

        cols[1].write("**resumen_ult_temporada.csv**")
        if df_ult is not None:
            cols[1].success("Encontrado")
        else:
            cols[1].warning("No encontrado")

        cols[2].write("**Modelo de producción**")
        if model is not None:
            cols[2].success("Cargado")
        else:
            cols[2].warning("No cargado")

        cols[3].write("**Metadatos y features**")
        if feature_order:
            cols[3].success(f"{len(feature_order)} features")
        else:
            cols[3].warning("No encontrado")

    st.subheader("Información")
    info_cols = st.columns(3)
    algo_name = meta.get("model_name") or (
        type(model).__name__ if model is not None else "—"
    )
    threshold = meta.get("decision_threshold")
    info_cols[0].metric("Algoritmo", algo_name)
    info_cols[1].metric(
        "Umbral de decisión",
        f"{threshold:.2f}" if isinstance(threshold, (int, float)) else "—",
    )
    info_cols[2].metric(
        "Artefactos",
        "Actualizados"
        if all([df_resumen is not None, df_ult is not None, model is not None])
        else "Incompletos",
    )

    st.markdown("---")

    st.subheader("Comparativo por modelo (Walk-Forward CV)")
    if df_resumen is None or df_resumen.empty:
        st.info(
            "No se encontró `resumen_comparativo.csv`. Ejecuta el script de entrenamiento comparativo para generarlo."
        )
    else:
        show_cols = [
            "Modelo",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "AUC-ROC",
            "F1-Score_std",
            "AUC-ROC_std",
        ]
        disp = df_resumen.copy()
        disponibles = [c for c in show_cols if c in disp.columns]
        sort_col = "F1-Score" if "F1-Score" in disponibles else disponibles[-1]
        disp = disp[disponibles].sort_values(sort_col, ascending=False)
        st.dataframe(disp, width="stretch")

        best = _best_model_by_f1(df_resumen)
        if best is not None:
            st.success(f"Mejor modelo (promedio F1): **{best}**")

    st.markdown("---")

    st.subheader("Rendimiento en la última temporada (hold-out)")
    if df_ult is None or df_ult.empty:
        st.info("No se encontró `resumen_ult_temporada.csv`.")
    else:
        sort_col = "F1-Score" if "F1-Score" in df_ult.columns else df_ult.columns[0]
        st.dataframe(
            df_ult.sort_values(sort_col, ascending=False),
            width="stretch",
        )

    st.markdown("---")

    st.subheader("Importancia de variables")
    if model is None:
        st.info("Modelo no cargado; no se puede calcular importancia.")
    else:
        feat_imp = _feature_importance_df(model, feature_order)
        if feat_imp is None or feat_imp.empty:
            st.info(
                "El modelo no expone `feature_importances_` o el orden de features no coincide."
            )
        else:
            st.dataframe(feat_imp, width="stretch")

    st.markdown("---")

    st.subheader("Descargas")
    c1, c2 = st.columns(2)
    if df_resumen is not None:
        c1.download_button(
            "Descargar resumen_comparativo.csv",
            data=df_resumen.to_csv(index=False).encode("utf-8-sig"),
            file_name="resumen_comparativo.csv",
            mime="text/csv",
        )
    else:
        c1.button("Descargar resumen_comparativo.csv", disabled=True)

    if df_ult is not None:
        c2.download_button(
            "Descargar resumen_ult_temporada.csv",
            data=df_ult.to_csv(index=False).encode("utf-8-sig"),
            file_name="resumen_ult_temporada.csv",
            mime="text/csv",
        )
    else:
        c2.button("Descargar resumen_ult_temporada.csv", disabled=True)
