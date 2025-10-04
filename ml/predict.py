"""Load the trained model and return predictions for a single observation.

The script reads a JSON payload that must contain numeric values for every
feature used during training. It outputs a JSON response with the predicted
class label and per-class probabilities. The script is designed to be called
from the Node.js backend via ``child_process``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from numpy.typing import NDArray

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "exoplanet_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an exoplanet prediction")
    parser.add_argument(
        "--json",
        dest="json_payload",
        help="Optional JSON string. If omitted, the script reads from STDIN.",
    )
    parser.add_argument(
        "--model",
        dest="model_path",
        default=str(MODEL_PATH),
        help="Override the default model path.",
    )
    parser.add_argument(
        "--metadata",
        dest="metadata_path",
        default=str(METADATA_PATH),
        help="Override the default metadata path.",
    )
    return parser.parse_args()


def load_artefacts(model_path: Path, metadata_path: Path) -> Dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Train the model before predicting."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. Train the model before predicting."
        )
    artefacts = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    artefacts["metadata"] = metadata
    return artefacts


def prepare_features(
    payload: Dict[str, Any], feature_names: List[str]
) -> Tuple[NDArray[np.float64], List[str]]:
    """Return a 2D numpy array matching the training feature order and a list of
    features that were missing from the payload."""

    row: List[float] = []
    missing_features: List[str] = []
    for feature in feature_names:
        if feature not in payload:
            missing_features.append(feature)
            row.append(np.nan)
        else:
            value = payload[feature]
            if isinstance(value, (int, float)):
                row.append(float(value))
            else:
                try:
                    row.append(float(value))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Feature '{feature}' value '{value}' could not be interpreted as a number."
                    ) from exc
    if missing_features:
        # The preprocessing pipeline includes an imputer, so NaNs are acceptable, but we
        # inform the caller so they can supply more complete data next time.
        sys.stderr.write(
            "Warning: the following features were missing and filled with NaN values: "
            + ", ".join(missing_features)
            + "\n"
        )
    return np.asarray([row], dtype=float), missing_features


def main() -> None:
    args = parse_args()

    if args.json_payload:
        payload = json.loads(args.json_payload)
    else:
        raw = sys.stdin.read().strip()
        if not raw:
            raise SystemExit("Missing JSON payload. Pass --json or pipe data via STDIN.")
        payload = json.loads(raw)

    if not isinstance(payload, dict):
        raise SystemExit("The JSON payload must be an object mapping feature names to values.")

    artefacts = load_artefacts(Path(args.model_path), Path(args.metadata_path))
    model = artefacts["pipeline"]
    label_encoder = artefacts["label_encoder"]
    feature_names: List[str] = artefacts["metadata"]["feature_names"]
    class_names: List[str] = artefacts["metadata"]["class_names"]

    features, missing_features = prepare_features(payload, feature_names)
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[0]

    label_index = int(predictions[0])
    predicted_label = label_encoder.inverse_transform([label_index])[0]

    response = {
        "prediction": predicted_label,
        "probabilities": {
            class_name: float(prob)
            for class_name, prob in zip(class_names, probabilities)
        },
        "missing_features": missing_features,
    }
    print(json.dumps(response))


if __name__ == "__main__":
    main()
