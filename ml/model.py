"""Train a RandomForestClassifier to classify exoplanet candidates.

This script expects CSV files containing labeled exoplanet observations in
`ml/data`. It consolidates all available numeric features, cleans the data, and
saves a trained scikit-learn Pipeline together with helpful metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "exoplanet_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

# Column names that are commonly used for the target label across exoplanet
# catalogues. The script looks for any of these (case-insensitive).
TARGET_CANDIDATES = [
    "koi_disposition",
    "disposition",
    "disposition_kepler",
    "k2_disposition",
    "tess_disposition",
    "tfopwg_disp",
    "status",
    "label",
]

# Minimum fraction of non-null values required for a numeric feature to remain
# in the training dataset. Columns with more missing data are dropped to keep
# the model robust.
MIN_VALID_FRACTION = 0.5


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Train the exoplanet classifier")
    parser.add_argument(
        "--data",
        dest="data_paths",
        nargs="*",
        default=None,
        help=(
            "Optional list of CSV files to use. If omitted, every CSV in ``ml/data`` "
            "is included."
        ),
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of the dataset to use for validation (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed to keep training runs reproducible.",
    )
    return parser.parse_args()


def find_target_column(df: pd.DataFrame) -> str:
    """Return the name of the target/label column.

    The function searches for known label column names. Raises a ``ValueError``
    if no candidate is found.
    """

    lower_columns = {col.lower(): col for col in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lower_columns:
            return lower_columns[candidate]
    raise ValueError(
        "Could not infer the target column. Please update TARGET_CANDIDATES or "
        "rename the label column to include one of the expected keywords."
    )


def load_datasets(paths: Iterable[Path]) -> Tuple[pd.DataFrame, str]:
    """Load, harmonise, and concatenate the provided CSV files."""

    frames: List[pd.DataFrame] = []
    label_column: str | None = None

    dataset_summaries: List[str] = []

    for path in paths:
        df = pd.read_csv(
            path,
            comment="#",
            na_values=["", "NULL", "NaN", "nan"],
            skipinitialspace=True,
        )
        df.columns = [col.strip() for col in df.columns]

        current_label = find_target_column(df)
        if label_column is None:
            label_column = current_label
        elif current_label != label_column:
            # Align the label column name so we can concatenate the datasets.
            df = df.rename(columns={current_label: label_column})
        frames.append(df)
        dataset_summaries.append(f"{path.name}: {len(df):,} rows")

    if not frames:
        raise FileNotFoundError(
            "No datasets were loaded. Ensure the CSV files are present or pass "
            "--data with valid file paths."
        )

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates()

    print("Loaded datasets:")
    for summary in dataset_summaries:
        print(f"  - {summary}")
    print(f"Combined dataset: {len(combined):,} rows \n")

    return combined, label_column  # type: ignore[arg-type]


def select_feature_columns(df: pd.DataFrame, label_column: str) -> List[str]:
    """Return a list of numeric feature columns that have sufficient data."""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_candidates = [col for col in numeric_cols if col != label_column]

    valid_features: List[str] = []
    for col in feature_candidates:
        non_null_fraction = df[col].notna().mean()
        if non_null_fraction >= MIN_VALID_FRACTION:
            valid_features.append(col)
    if not valid_features:
        raise ValueError(
            "No numerical feature columns met the minimum data threshold. "
            "Consider lowering MIN_VALID_FRACTION or inspecting the dataset."
        )
    return valid_features


def build_pipeline(feature_names: List[str]) -> Pipeline:
    """Create a preprocessing + model pipeline for numeric features."""

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_names),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train_model(
    df: pd.DataFrame, label_column: str, test_size: float, random_state: int
) -> Dict[str, Any]:
    """Train the model and return all artefacts that need to be persisted."""

    feature_names = select_feature_columns(df, label_column)
    X = df[feature_names]
    y_raw = df[label_column].astype(str)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    pipeline = build_pipeline(feature_names)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_valid)
    report = classification_report(
        y_valid,
        y_pred,
        target_names=label_encoder.classes_.tolist(),
        digits=3,
    )

    print("Validation performance:\n")
    print(report)

    artefacts: Dict[str, Any] = {
        "pipeline": pipeline,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "label_column": label_column,
    }
    return artefacts


def save_model(artefacts: Dict[str, Any]) -> None:
    """Persist the trained model and metadata to disk."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "pipeline": artefacts["pipeline"],
            "label_encoder": artefacts["label_encoder"],
        },
        MODEL_PATH,
    )

    metadata = {
        "feature_names": artefacts["feature_names"],
        "label_column": artefacts["label_column"],
        "class_names": artefacts["label_encoder"].classes_.tolist(),
        "model_path": str(MODEL_PATH),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")


def main() -> None:
    args = parse_args()

    if args.data_paths:
        csv_paths = [Path(path) for path in args.data_paths]
    else:
        csv_paths = sorted(DATA_DIR.glob("*.csv"))

    if not csv_paths:
        raise SystemExit(
            "No CSV files found. Add the Kepler, K2, and TESS datasets to ml/data or "
            "pass them explicitly via --data."
        )

    combined_df, label_column = load_datasets(csv_paths)
    artefacts = train_model(
        combined_df,
        label_column=label_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    save_model(artefacts)


if __name__ == "__main__":
    main()
