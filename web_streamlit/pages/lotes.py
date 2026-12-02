# web_streamlit/pages/lotes.py

import io
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st

# Asegurar sys.path con la raíz del proyecto
APP_ROOT = Path(__file__).resolve().parents[1]  # web_streamlit
PROJECT_ROOT = APP_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.features import (
    crear_features_contextuales,
    crear_features_numericas,
)
from core.validation import EXPECTED_FEATURES_31, validate_features_dataframe
from utils.model_io import clasificar_riesgo, load_prediction_assets

logger = logging.getLogger(__name__)

ASSETS_DIR = APP_ROOT / "assets"
MIN_MINUTES = 450  # Umbral metodológico mínimo de rodaje representativo

# Mapeo de columnas de entrada del usuario (español / nombres comunes) a nombres canónicos
COLUMN_RENAME_MAP = {
    "minutos_jugados_total": "minutesPlayed",
    "minutos": "minutesPlayed",
    "minutos_jugados": "minutesPlayed",
    "partidos_totales": "appearances",
    "partidos": "appearances",
    "presencias": "appearances",
    "partidos_titular": "started",
    "goles": "goals",
    "asistencias": "assists",
    "tiros_totales": "totalShots",
    "tiros": "totalShots",
    "tiros_puerta": "shotsOnTarget",
    "tiros_al_arco": "shotsOnTarget",
    "tiros_fuera": "shotsOffTarget",
    "tiros_bloqueados": "blockedShots",
    "pases_clave": "keyPasses",
    "pases_totales": "totalPasses",
    "pases_completados": "accuratePasses",
    "pases_acertados": "accuratePasses",
    "pases_ultimo_tercio": "accurateFinalThirdPasses",
    "accurateFinalThirdPasses": "accurateFinalThirdPasses",
    "centros_acertados": "accurateCrosses",
    "accurate_crosses": "accurateCrosses",
    "balones_largos_acertados": "accurateLongBalls",
    "accurate_long_balls": "accurateLongBalls",
    "despejes": "clearances",
    "regates_exitosos": "successfulDribbles",
    "duelos_aereos_ganados": "aerialDuelsWon",
    "regateado": "dribbledPast",
    "veces_regateado": "dribbledPast",
    "faltas_cometidas": "fouls",
    "faltas_recibidas": "wasFouled",
    "was_fouled": "wasFouled",
    "offsides": "offsides",
    "fueras_de_juego": "offsides",
    "tarjetas_amarillas": "yellowCards",
    "penales_ejecutados": "penaltiesTaken",
    "penaltiesTaken": "penaltiesTaken",
    "goles_penal": "penaltyGoals",
    "penaltyGoals": "penaltyGoals",
    "nacionalidad": "nacionalidad_str",
    "pais": "nacionalidad_str",
}


@st.cache_resource(show_spinner="Cargando modelo de evaluación por lotes...")
def _load_batch_artifacts():
    """Carga el modelo de producción, metadatos y umbral usando load_prediction_assets."""
    model, metadata, _ = load_prediction_assets(ASSETS_DIR)
    threshold = float(metadata.get("decision_threshold", 0.5))
    return model, metadata, threshold


def featurize_batch_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Transforma un DataFrame crudo al formato exacto de 31 features de producción,
    utilizando el pipeline unificado y validado de core/features.py y core/validation.py.

    Retorna:
        df_norm: DataFrame con metadata limpia y minutos normalizados.
        X_validated: DataFrame con las 31 features en orden exacto validado.
    """
    df = df_raw.copy()
    df.columns = [c.strip() for c in df.columns]

    # Renombrar columnas a nombres canónicos
    for old_col, new_col in COLUMN_RENAME_MAP.items():
        if old_col in df.columns and new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)

    # Columnas contextuales obligatorias con valores por defecto
    if "club_destino" not in df.columns:
        df["club_destino"] = "Sin Destino"
    if "club_origen" not in df.columns:
        df["club_origen"] = "Libre"
    if "posicion" not in df.columns:
        df["posicion"] = "Mediocampista"
    if "nacionalidad_str" not in df.columns:
        df["nacionalidad_str"] = "Perú"
    if "edad" not in df.columns:
        df["edad"] = 25
    if "nombre_jugador" not in df.columns:
        df["nombre_jugador"] = [f"Jugador {i + 1}" for i in range(len(df))]

    # Validar coherencia entre tiros
    for c in ["shotsOnTarget", "shotsOffTarget", "blockedShots", "totalShots"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    suma_tiros = df["shotsOnTarget"] + df["shotsOffTarget"] + df["blockedShots"]
    df["totalShots"] = np.maximum(df["totalShots"], suma_tiros)

    # 1. Pipeline numérico y contextual canónico
    df_featured = crear_features_numericas(df)
    df_featured = crear_features_contextuales(df_featured)

    # 2. Seleccionar exactamente las 31 features requeridas
    missing_features = [f for f in EXPECTED_FEATURES_31 if f not in df_featured.columns]
    for mf in missing_features:
        df_featured[mf] = 0.0

    X_final = df_featured[EXPECTED_FEATURES_31].copy()

    # 3. Validación estricta de schema y rangos en tiempo de ejecución
    validate_features_dataframe(X_final)

    return df, X_final


def render():
    st.title("Evaluación por Lotes")
    st.caption(
        "Sube un archivo Excel o CSV con métricas de jugadores. La plataforma aplicará la ingeniería de características "
        "oficial y evaluará el riesgo predictivo con el modelo RandomForest optimizado."
    )

    with st.expander("ℹ️ Metodología y Reglas de Evaluación", expanded=True):
        st.markdown(
            f"""
        1. **Descarga la plantilla** para garantizar la compatibilidad de columnas.
        2. **Guarda de Inactividad (< {MIN_MINUTES} min):** Siguiendo la metodología de la tesis, los jugadores con menos de {MIN_MINUTES} minutos jugados
           se clasifican de forma directa como **Muestra Insuficiente / Alto Riesgo Directo**, sin extrapolar métricas con bajo rodaje.
        3. **Inferencia de Rendimiento (≥ {MIN_MINUTES} min):** Para jugadores con rodaje representativo, el modelo calcula la probabilidad matemática
           de riesgo basada en métricas estandarizadas por 90 minutos y contexto táctico.
        """
        )

    render_boton_plantilla()
    st.markdown("---")

    archivo = st.file_uploader(
        "Sube tu archivo Excel o CSV",
        type=["xlsx", "xls", "csv"],
        help="Usa la plantilla oficial para asegurar compatibilidad de datos",
    )

    if not archivo:
        return

    try:
        if archivo.name.endswith(".csv"):
            df_raw = pd.read_csv(archivo, sep=None, engine="python")
        else:
            df_raw = pd.read_excel(archivo)
    except Exception as e:
        st.error(f"❌ Error al leer el archivo: {e}")
        return

    st.success(f"✅ Archivo cargado: **{archivo.name}** ({len(df_raw)} registros)")
    st.markdown("### Vista previa de datos ingresados")
    st.dataframe(df_raw.head(10), width="stretch")

    # Cargar modelo y configuración
    try:
        model, metadata, threshold = _load_batch_artifacts()
    except Exception as e:
        st.error(f"❌ Error al cargar modelo de producción: {e}")
        return

    # Transformación de features
    try:
        df_norm, X = featurize_batch_dataframe(df_raw)
    except Exception as e:
        st.error(f"❌ Error en validación de features: {e}")
        return

    # Inferencia con respeto estricto de la guarda de negocio (< 450 minutos)
    with st.spinner("Ejecutando pipeline de inferencia por lotes..."):
        minutos = df_norm["minutesPlayed"].fillna(0).astype(int)
        mask_inactivos = minutos < MIN_MINUTES
        mask_activos = ~mask_inactivos

        predicciones = [""] * len(df_norm)
        probabilidades = [np.nan] * len(df_norm)

        # 1. Inactivos / Muestra insuficiente (< 450 min): Alto Riesgo Directo
        for idx in df_norm[mask_inactivos].index:
            predicciones[idx] = "Muestra Insuficiente (Alto Riesgo)"
            probabilidades[idx] = 1.0

        # 2. Activos (>= 450 min): Inferencia con RandomForest
        if mask_activos.any():
            X_activos = X.loc[mask_activos]
            if hasattr(model, "predict_proba"):
                probas_activos = model.predict_proba(X_activos)[:, 1]
            else:
                probas_activos = model.predict(X_activos).astype(float)

            for idx, prob in zip(df_norm[mask_activos].index, probas_activos):
                etiqueta, _ = clasificar_riesgo(prob, threshold)
                predicciones[idx] = etiqueta
                probabilidades[idx] = float(prob)

    # Construir tabla de resultados
    resultados = pd.DataFrame(index=df_norm.index)
    resultados["Jugador"] = df_norm.get("nombre_jugador", "").astype(str)
    resultados["Evaluación"] = predicciones
    resultados["Probabilidad Riesgo"] = [
        f"{p * 100:.1f}%" if not np.isnan(p) else "N/A" for p in probabilidades
    ]
    resultados["Minutos"] = minutos
    resultados["Edad"] = df_norm.get("edad", 25).fillna(25).astype(int)
    resultados["Posición"] = df_norm.get("posicion", "Desconocida").astype(str)
    resultados["Nacionalidad"] = df_norm.get("nacionalidad_str", "Otras").astype(str)
    resultados["Club Origen"] = df_norm.get("club_origen", "Libre").astype(str)
    resultados["Club Destino"] = df_norm.get("club_destino", "Sin Destino").astype(str)

    st.markdown("### 📊 Resultados de la Evaluación por Lotes")

    n_insuficientes = mask_inactivos.sum()
    n_alto = sum(1 for p in predicciones if p == "ALTO RIESGO")
    n_bajo = sum(1 for p in predicciones if p == "BAJO RIESGO")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Jugadores", len(df_norm))
    c2.metric("Bajo Riesgo", n_bajo)
    c3.metric("Alto Riesgo", n_alto)
    c4.metric("Muestra Insuficiente (<450m)", n_insuficientes)

    if n_insuficientes > 0:
        st.warning(
            f"ℹ️ {n_insuficientes} jugador(es) tienen menos de {MIN_MINUTES} minutos jugados. "
            "Han sido clasificados automáticamente como 'Muestra Insuficiente (Alto Riesgo)' "
            "conforme al criterio de disponibilidad deportiva del estudio."
        )

    st.dataframe(resultados, width="stretch")

    # Descarga CSV
    csv_data = resultados.to_csv(index=False, sep=";", encoding="utf-8-sig")
    st.download_button(
        label="📥 Descargar Reporte de Fichajes (CSV)",
        data=csv_data,
        file_name="reporte_evaluacion_lotes.csv",
        mime="text/csv",
    )


def render_boton_plantilla():
    """Genera la plantilla Excel con nombres de columnas estandarizados."""
    plantilla_df = pd.DataFrame(
        {
            "nombre_jugador": ["Ejemplo Atacante", "Ejemplo Mediocentro"],
            "edad": [26, 28],
            "posicion": ["Delantero centro", "Mediocentro"],
            "nacionalidad_str": ["Perú", "Uruguay"],
            "club_origen": ["Cienciano", "Montevideo City Torque"],
            "club_destino": ["Club Alianza Lima", "Universitario de Deportes"],
            "minutesPlayed": [1800, 2100],
            "appearances": [22, 28],
            "started": [18, 24],
            "goals": [9, 3],
            "assists": [4, 7],
            "totalShots": [45, 25],
            "shotsOnTarget": [22, 10],
            "shotsOffTarget": [15, 10],
            "blockedShots": [8, 5],
            "keyPasses": [20, 35],
            "successfulDribbles": [18, 12],
            "totalPasses": [450, 980],
            "accuratePasses": [340, 830],
            "accurateFinalThirdPasses": [65, 140],
            "accurateCrosses": [12, 25],
            "accurateLongBalls": [8, 45],
            "clearances": [10, 28],
            "aerialDuelsWon": [25, 30],
            "dribbledPast": [8, 15],
            "fouls": [24, 32],
            "wasFouled": [35, 28],
            "offsides": [14, 4],
            "yellowCards": [3, 5],
            "penaltiesTaken": [3, 1],
            "penaltyGoals": [3, 1],
        }
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        plantilla_df.to_excel(writer, sheet_name="Plantilla_Fichajes", index=False)
    buffer.seek(0)

    st.download_button(
        label="📄 Descargar Plantilla Excel Oficial",
        data=buffer,
        file_name="plantilla_fichajes_liga1.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
