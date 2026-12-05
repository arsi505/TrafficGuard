"""Schema validation and safe raw CSV loading for Metro Interstate Traffic Volume."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: tuple[str, ...] = (
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "traffic_volume",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "holiday",
    "weather_main",
    "weather_description",
)

TIMESTAMP_COLUMN: str = "date_time"

EMPTY_STRING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "null"})


class SchemaValidationError(ValueError):
    """Raised when a dataset fails mandatory structural schema validation."""


@dataclass
class SchemaValidationReport:
    """Structured report returned by schema validation without mutating raw data."""

    is_structurally_valid: bool
    has_data_quality_issues: bool
    row_count: int
    column_count: int
    actual_columns: list[str]
    missing_columns: list[str]
    extra_columns: list[str]
    column_order_matches: bool
    raw_dtypes: dict[str, str]
    parsed_dtypes: dict[str, str]
    null_counts: dict[str, int] = field(default_factory=dict)
    empty_string_counts: dict[str, int] = field(default_factory=dict)
    non_numeric_counts: dict[str, int] = field(default_factory=dict)
    infinite_counts: dict[str, int] = field(default_factory=dict)
    invalid_timestamp_count: int = 0
    empty_row_count: int = 0
    categorical_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation report into JSON-compatible dictionary."""
        return asdict(self)


def load_raw_csv(dataset_path: str | Path) -> pd.DataFrame:
    """Load the raw dataset CSV while preserving literal 'None' in the holiday column.

    Uses ``keep_default_na=False`` so that non-holiday entries encoded as ``"None"``
    are preserved as strings rather than coerced to ``NaN``.
    """
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path, keep_default_na=False)


def _is_empty_or_token(series: pd.Series) -> pd.Series:
    """Identify null, blank, or NA-like string tokens (excluding literal 'None' in holiday)."""
    is_null = series.isna()
    as_str = series.astype(str).str.strip()
    lowered = as_str.str.lower()
    return is_null | lowered.isin(EMPTY_STRING_TOKENS)


def validate_schema(
    df: pd.DataFrame,
    raise_on_structural_error: bool = False,
) -> SchemaValidationReport:
    """Validate columns, dtypes, numeric/timestamp parsing, and categorical fields."""
    actual_cols = [str(c) for c in df.columns]
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in EXPECTED_COLUMNS]
    order_matches = actual_cols == list(EXPECTED_COLUMNS)

    errors: list[str] = []
    warnings: list[str] = []

    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
    if extra_cols:
        warnings.append(f"Unexpected extra columns present: {extra_cols}")
    if not missing_cols and not extra_cols and not order_matches:
        warnings.append("All expected columns are present, but column order differs.")

    raw_dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    parsed_dtypes: dict[str, str] = {}
    null_counts: dict[str, int] = {}
    empty_string_counts: dict[str, int] = {}
    non_numeric_counts: dict[str, int] = {}
    infinite_counts: dict[str, int] = {}
    invalid_timestamp_count = 0
    categorical_summaries: dict[str, dict[str, Any]] = {}

    for col in actual_cols:
        series = df[col]
        null_counts[col] = int(series.isna().sum())
        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            stripped = series.fillna("").astype(str).str.strip()
            empty_mask = (stripped == "") & (~series.isna())
            empty_string_counts[col] = int(empty_mask.sum())
        else:
            empty_string_counts[col] = 0

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        parsed_dtypes[col] = str(numeric_series.dtype)
        # Count values that failed numeric conversion (excluding original nulls)
        failed_conv = int((numeric_series.isna() & ~df[col].isna()).sum())
        non_numeric_counts[col] = failed_conv
        finite_vals = numeric_series.to_numpy(dtype=np.float64, copy=False)
        inf_count = int(np.isinf(finite_vals).sum())
        infinite_counts[col] = inf_count
        if failed_conv > 0:
            warnings.append(f"Column '{col}' has {failed_conv} non-numeric/empty record(s).")
        if inf_count > 0:
            warnings.append(f"Column '{col}' has {inf_count} infinite value(s).")

    if TIMESTAMP_COLUMN in df.columns:
        ts_series = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="coerce")
        parsed_dtypes[TIMESTAMP_COLUMN] = str(ts_series.dtype)
        invalid_timestamp_count = int(ts_series.isna().sum())
        if invalid_timestamp_count > 0:
            warnings.append(
                f"Timestamp column '{TIMESTAMP_COLUMN}' has {invalid_timestamp_count} invalid record(s)."
            )

    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col]
        parsed_dtypes[col] = "string"
        as_str = series.astype(str).str.strip()
        empty_or_tok = _is_empty_or_token(series)
        # Literal "None" is expected in holiday; flag it as unexpected if seen in weather columns
        none_literal_count = int((as_str == "None").sum())
        unexpected_values: list[str] = []
        if col != "holiday" and none_literal_count > 0:
            unexpected_values.append("None")
        if int(empty_or_tok.sum()) > 0:
            unexpected_values.extend(sorted(as_str[empty_or_tok].unique().tolist()))

        # Flag purely numeric strings in weather_main / weather_description
        if col in {"weather_main", "weather_description"}:
            numeric_like = as_str[as_str.str.fullmatch(r"[-+]?\d+(\.\d+)?")].unique().tolist()
            unexpected_values.extend(sorted(numeric_like))

        unexpected_values = sorted(set(unexpected_values))
        if unexpected_values:
            warnings.append(f"Column '{col}' has unexpected categorical tokens: {unexpected_values}")

        value_counts = {str(k): int(v) for k, v in as_str.value_counts().items()}
        categorical_summaries[col] = {
            "unique_count": len(value_counts),
            "empty_or_token_count": int(empty_or_tok.sum()),
            "none_literal_count": none_literal_count,
            "unexpected_values": unexpected_values,
            "value_counts": value_counts,
        }

    # Check completely empty records across all columns
    if len(df) > 0 and len(actual_cols) > 0:
        all_empty_mask = pd.DataFrame(
            {_c: _is_empty_or_token(df[_c]) for _c in actual_cols}
        ).all(axis=1)
        empty_row_count = int(all_empty_mask.sum())
    else:
        empty_row_count = 0

    if empty_row_count > 0:
        warnings.append(f"Found {empty_row_count} completely empty row(s).")

    is_structurally_valid = len(missing_cols) == 0 and len(df) > 0
    if len(df) == 0:
        errors.append("Dataset contains zero rows.")

    has_data_quality_issues = bool(
        errors
        or warnings
        or any(v > 0 for v in null_counts.values())
        or any(v > 0 for v in empty_string_counts.values())
        or any(v > 0 for v in non_numeric_counts.values())
        or any(v > 0 for v in infinite_counts.values())
        or invalid_timestamp_count > 0
        or empty_row_count > 0
    )

    report = SchemaValidationReport(
        is_structurally_valid=is_structurally_valid,
        has_data_quality_issues=has_data_quality_issues,
        row_count=int(len(df)),
        column_count=int(len(actual_cols)),
        actual_columns=actual_cols,
        missing_columns=missing_cols,
        extra_columns=extra_cols,
        column_order_matches=order_matches,
        raw_dtypes=raw_dtypes,
        parsed_dtypes=parsed_dtypes,
        null_counts=null_counts,
        empty_string_counts=empty_string_counts,
        non_numeric_counts=non_numeric_counts,
        infinite_counts=infinite_counts,
        invalid_timestamp_count=invalid_timestamp_count,
        empty_row_count=empty_row_count,
        categorical_summaries=categorical_summaries,
        errors=errors,
        warnings=warnings,
    )

    if raise_on_structural_error and not is_structurally_valid:
        raise SchemaValidationError("; ".join(errors))

    return report
