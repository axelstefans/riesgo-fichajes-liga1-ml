"""
core/validation.py
Runtime DataFrame schema and domain boundary validation for feature engineering and inference.
"""

from typing import Any
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


class DataFrameValidationError(ValueError):
    """Raised when a DataFrame violates structural, type, or domain constraints."""


# Production feature list (31 features)
EXPECTED_FEATURES_31: list[str] = [
    "accurateCrosses_p90",
    "accurateFinalThirdPasses_p90",
    "accurateLongBalls_p90",
    "accuratePassesPercentage",
    "aerialDuelsWon_p90",
    "assists_p90",
    "blockedShots_p90",
    "clearances_p90",
    "contexto_equipo_top",
    "dribbledPast_p90",
    "edad",
    "fouls_p90",
    "goalConversionPercentage",
    "goals_p90",
    "keyPasses_p90",
    "minutesPlayed",
    "nac_Argentina",
    "nac_Colombia",
    "nac_Perú",
    "nac_Uruguay",
    "offsides_p90",
    "penaltyConversionPercentage",
    "pos_Delantero",
    "pos_Mediocampista",
    "proviene_club_grande",
    "proviene_liga_extranjera",
    "shotsOffTarget_p90",
    "shotsOnTarget_p90",
    "successfulDribbles_p90",
    "wasFouled_p90",
    "yellowCards_p90",
]

# Domain range constraints: (min_inclusive, max_inclusive)
DOMAIN_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    # Percentages: [0.0, 100.0]
    "accuratePassesPercentage": (0.0, 100.0),
    "goalConversionPercentage": (0.0, 100.0),
    "penaltyConversionPercentage": (0.0, 100.0),
    # Volume & Age (non-negative)
    "minutesPlayed": (0.0, None),
    "edad": (0.0, None),
    # Contextual & Demographics binary flags: [0, 1]
    "contexto_equipo_top": (0.0, 1.0),
    "proviene_club_grande": (0.0, 1.0),
    "proviene_liga_extranjera": (0.0, 1.0),
    "nac_Argentina": (0.0, 1.0),
    "nac_Colombia": (0.0, 1.0),
    "nac_Perú": (0.0, 1.0),
    "nac_Uruguay": (0.0, 1.0),
    "pos_Delantero": (0.0, 1.0),
    "pos_Mediocampista": (0.0, 1.0),
}


def validate_features_dataframe(
    df: pd.DataFrame,
    expected_columns: list[str] | None = None,
    enforce_column_order: bool = True,
) -> pd.DataFrame:
    """
    Validates a feature DataFrame against structural, typing, nullability,
    and domain-bound requirements.

    Args:
        df: The pandas DataFrame to validate.
        expected_columns: Expected list of feature names (defaults to EXPECTED_FEATURES_31).
        enforce_column_order: If True, validates exact sequential ordering of columns.

    Returns:
        The validated DataFrame.

    Raises:
        DataFrameValidationError: If any validation rule fails.
    """
    if expected_columns is None:
        expected_columns = EXPECTED_FEATURES_31

    errors: list[str] = []

    # 1. Structural checks
    if not isinstance(df, pd.DataFrame):
        raise DataFrameValidationError(
            f"Tipo de entrada inválido: se esperaba pandas.DataFrame, se recibió {type(df).__name__}"
        )

    if df.empty:
        raise DataFrameValidationError("El DataFrame está vacío (0 filas).")

    actual_columns = list(df.columns)
    missing_cols = [col for col in expected_columns if col not in actual_columns]
    extra_cols = [col for col in actual_columns if col not in expected_columns]

    if len(actual_columns) != len(expected_columns):
        errors.append(
            f"Se esperaban {len(expected_columns)} features, pero se recibieron {len(actual_columns)} features."
        )

    if missing_cols:
        errors.append(f"Columnas requeridas faltantes ({len(missing_cols)}): {missing_cols}")
    if extra_cols:
        errors.append(f"Columnas extra no esperadas ({len(extra_cols)}): {extra_cols}")

    if enforce_column_order and not missing_cols and not extra_cols:
        if actual_columns != expected_columns:
            errors.append("El orden de las columnas no coincide exactamente con el schema de producción.")

    # Abort early if structural presence fails
    if errors:
        raise DataFrameValidationError("Fallas estructurales en DataFrame:\n - " + "\n - ".join(errors))

    # 2. Type correctness & Null/Inf checks
    non_numeric_cols = [
        col for col in expected_columns if not is_numeric_dtype(df[col])
    ]
    if non_numeric_cols:
        errors.append(f"Columnas con tipo no numérico detectadas: {non_numeric_cols}")

    nan_cols = [col for col in expected_columns if df[col].isna().any()]
    if nan_cols:
        errors.append(f"Valores nulos (NaN/None) encontrados en columnas: {nan_cols}")

    # Check for inf / -inf only on numeric columns
    numeric_cols = [c for c in expected_columns if c not in non_numeric_cols]
    if numeric_cols:
        inf_cols = [col for col in numeric_cols if np.isinf(df[col].values).any()]
        if inf_cols:
            errors.append(f"Valores infinitos (inf/-inf) encontrados en columnas: {inf_cols}")

    # 3. Domain & Range bounds checks
    for col in numeric_cols:
        # Default for per-90 metrics is non-negative [0, inf)
        min_val, max_val = DOMAIN_BOUNDS.get(col, (0.0, None))

        if min_val is not None and (df[col] < min_val).any():
            violating_min = df[col][df[col] < min_val].iloc[0]
            errors.append(
                f"Columna '{col}' contiene valores menores al límite mínimo ({violating_min} < {min_val})"
            )

        if max_val is not None and (df[col] > max_val).any():
            violating_max = df[col][df[col] > max_val].iloc[0]
            errors.append(
                f"Columna '{col}' contiene valores mayores al límite máximo ({violating_max} > {max_val})"
            )

    # 4. Final validation verdict
    if errors:
        raise DataFrameValidationError(
            f"Fallo en validación de schema en tiempo de ejecución ({len(errors)} errores):\n - "
            + "\n - ".join(errors)
        )

    return df
