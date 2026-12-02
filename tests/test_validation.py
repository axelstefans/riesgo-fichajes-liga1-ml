"""
tests/test_validation.py
Unit tests for runtime DataFrame schema validation and domain boundary guards.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

# Guarantee project root and web_streamlit are in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_STREAMLIT_DIR = ROOT_DIR / "web_streamlit"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(WEB_STREAMLIT_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_STREAMLIT_DIR))

from core.validation import (
    EXPECTED_FEATURES_31,
    DataFrameValidationError,
    validate_features_dataframe,
)
from utils.model_io import predict_proba_safe


@pytest.fixture
def valid_feature_vector() -> pd.DataFrame:
    """Fixture providing a realistic, valid single-row 31-feature DataFrame."""
    data = {
        "accurateCrosses_p90": 0.45,
        "accurateFinalThirdPasses_p90": 5.2,
        "accurateLongBalls_p90": 2.1,
        "accuratePassesPercentage": 78.5,
        "aerialDuelsWon_p90": 1.2,
        "assists_p90": 0.15,
        "blockedShots_p90": 0.3,
        "clearances_p90": 1.8,
        "contexto_equipo_top": 1,
        "dribbledPast_p90": 0.6,
        "edad": 26.0,
        "fouls_p90": 1.1,
        "goalConversionPercentage": 14.5,
        "goals_p90": 0.35,
        "keyPasses_p90": 1.4,
        "minutesPlayed": 1620.0,
        "nac_Argentina": 0,
        "nac_Colombia": 0,
        "nac_Perú": 1,
        "nac_Uruguay": 0,
        "offsides_p90": 0.2,
        "penaltyConversionPercentage": 100.0,
        "pos_Delantero": 1,
        "pos_Mediocampista": 0,
        "proviene_club_grande": 0,
        "proviene_liga_extranjera": 1,
        "shotsOffTarget_p90": 0.8,
        "shotsOnTarget_p90": 0.6,
        "successfulDribbles_p90": 1.0,
        "wasFouled_p90": 1.5,
        "yellowCards_p90": 0.2,
    }
    return pd.DataFrame([data])[EXPECTED_FEATURES_31]


def test_validate_features_dataframe_clean_vector(valid_feature_vector):
    """Clean feature vectors matching schema and bounds must pass without exception."""
    result = validate_features_dataframe(valid_feature_vector)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == EXPECTED_FEATURES_31


def test_validate_features_dataframe_missing_and_extra_columns(valid_feature_vector):
    """Missing or unexpected columns must be flagged as structural errors."""
    # 1. Missing column
    df_missing = valid_feature_vector.drop(columns=["accurateCrosses_p90"])
    with pytest.raises(DataFrameValidationError, match="Columnas requeridas faltantes"):
        validate_features_dataframe(df_missing)

    # 2. Extra unexpected column
    df_extra = valid_feature_vector.copy()
    df_extra["unwanted_metric"] = 99.0
    with pytest.raises(DataFrameValidationError, match="Columnas extra no esperadas"):
        validate_features_dataframe(df_extra)


def test_validate_features_dataframe_non_numeric_dtype(valid_feature_vector):
    """String or object columns where numbers are expected must be rejected."""
    df_corrupted = valid_feature_vector.copy()
    df_corrupted["edad"] = "veintiseis"  # Corrupt numeric float into string

    with pytest.raises(DataFrameValidationError, match="Columnas con tipo no numérico"):
        validate_features_dataframe(df_corrupted)


def test_validate_features_dataframe_nan_and_inf(valid_feature_vector):
    """Null (NaN/None) or infinite (inf/-inf) values must be rejected."""
    # 1. NaN value
    df_nan = valid_feature_vector.copy()
    df_nan.loc[0, "goals_p90"] = np.nan
    with pytest.raises(DataFrameValidationError, match="Valores nulos"):
        validate_features_dataframe(df_nan)

    # 2. Infinite value
    df_inf = valid_feature_vector.copy()
    df_inf.loc[0, "keyPasses_p90"] = np.inf
    with pytest.raises(DataFrameValidationError, match="Valores infinitos"):
        validate_features_dataframe(df_inf)


def test_validate_features_dataframe_domain_bounds(valid_feature_vector):
    """Values violating domain bounds must be caught and reported."""
    # 1. Negative minutes played
    df_neg_min = valid_feature_vector.copy()
    df_neg_min.loc[0, "minutesPlayed"] = -45.0
    with pytest.raises(DataFrameValidationError, match="menores al límite mínimo"):
        validate_features_dataframe(df_neg_min)

    # 2. Percentage > 100%
    df_overflow_pct = valid_feature_vector.copy()
    df_overflow_pct.loc[0, "accuratePassesPercentage"] = 105.0
    with pytest.raises(DataFrameValidationError, match="mayores al límite máximo"):
        validate_features_dataframe(df_overflow_pct)

    # 3. Binary flag out of {0, 1} range
    df_invalid_flag = valid_feature_vector.copy()
    df_invalid_flag.loc[0, "contexto_equipo_top"] = 3
    with pytest.raises(DataFrameValidationError, match="mayores al límite máximo"):
        validate_features_dataframe(df_invalid_flag)

    # 4. Negative per-90 metric
    df_neg_p90 = valid_feature_vector.copy()
    df_neg_p90.loc[0, "fouls_p90"] = -1.2
    with pytest.raises(DataFrameValidationError, match="menores al límite mínimo"):
        validate_features_dataframe(df_neg_p90)


def test_predict_proba_safe_triggers_validation_guard(valid_feature_vector):
    """predict_proba_safe must trigger validation error before querying the model."""
    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.2, 0.8]])

    # Inject negative minutes into DataFrame
    invalid_df = valid_feature_vector.copy()
    invalid_df.loc[0, "minutesPlayed"] = -100.0

    with pytest.raises(DataFrameValidationError, match="menores al límite mínimo"):
        predict_proba_safe(mock_model, invalid_df)

    # Verify model was never queried
    mock_model.predict_proba.assert_not_called()


def test_featurize_batch_dataframe_produces_valid_31_features():
    """Verify that batch featurization on raw user input produces compliant 31 features."""
    from web_streamlit.pages.lotes import featurize_batch_dataframe

    raw_batch = pd.DataFrame(
        [
            {
                "nombre_jugador": "Delantero Test",
                "edad": 27,
                "posicion": "Delantero centro",
                "nacionalidad": "Argentina",
                "club_origen": "Boca Juniors",
                "club_destino": "Club Alianza Lima",
                "minutos_jugados_total": 1200,
                "goles": 8,
                "asistencias": 3,
                "tiros_totales": 35,
                "tiros_puerta": 18,
                "pases_clave": 12,
                "pases_totales": 320,
                "pases_completados": 240,
                "accurateFinalThirdPasses": 45,
                "centros_acertados": 10,
                "balones_largos_acertados": 8,
                "despejes": 4,
                "duelos_aereos_ganados": 15,
                "regates_exitosos": 12,
                "veces_regateado": 4,
                "faltas_cometidas": 18,
                "faltas_recibidas": 22,
                "offsides": 9,
                "tarjetas_amarillas": 2,
                "penales_ejecutados": 2,
                "goles_penal": 2,
            },
            {
                "nombre_jugador": "Volante Inactivo",
                "edad": 22,
                "posicion": "Mediocentro",
                "nacionalidad": "Perú",
                "minutos_jugados_total": 180,
                "totalPasses": 80,
                "accuratePasses": 65,
            },
        ]
    )

    df_norm, X = featurize_batch_dataframe(raw_batch)

    assert len(X) == 2
    assert list(X.columns) == EXPECTED_FEATURES_31
    assert (X["minutesPlayed"] == [1200.0, 180.0]).all()
    # Ensure validate_features_dataframe does not raise
    validated = validate_features_dataframe(X)
    assert len(validated) == 2

