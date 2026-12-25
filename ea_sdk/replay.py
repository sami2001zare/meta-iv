"""Local validation on shuffled training rows; not an official score."""
import argparse
import importlib
import json
from pathlib import Path
import re
import sys

import pandas as pd

DEFAULT_LOOKBACK = 1


def validate_manifest(package):
    manifest = json.loads((package / "manifest.json").read_text())
    schema = json.loads((Path(__file__).resolve().parents[1] /
                         "schemas/manifest.schema.json").read_text())
    try:
        import jsonschema
    except ImportError:
        if not isinstance(manifest, dict) or set(manifest) != set(schema["required"]):
            raise ValueError("Invalid manifest keys")
        for key, rule in schema["properties"].items():
            value = manifest[key]
            if "const" in rule and value != rule["const"]:
                raise ValueError("Invalid manifest value: " + key)
            if rule.get("type") == "string" and not isinstance(value, str):
                raise ValueError("Expected string: " + key)
            if "pattern" in rule and not re.search(rule["pattern"], value):
                raise ValueError("Invalid manifest format: " + key)
    else:
        jsonschema.Draft202012Validator(schema).validate(manifest)
    for key in ("artifacts_dir", "requirements_file"):
        resolved = (package / manifest[key]).resolve()
        if not resolved.is_relative_to(package):
            raise ValueError("Package path escapes root")
        if key == "artifacts_dir" and not resolved.is_dir():
            raise ValueError("Missing artifacts directory")
        if key == "requirements_file" and not resolved.is_file():
            raise ValueError("Missing requirements file")
    return manifest


def check_prediction(prediction, index):
    if (isinstance(prediction, bool)
            or not isinstance(prediction, int)
            or prediction not in (-1, 0, 1)):
        raise ValueError(f"Invalid prediction at row {index}: {prediction!r}")


def run_self_contained_section(model, features, start, end, lookback=1):
    """Shuffled independent rows; no temporal window or warm-up."""
    if lookback != 1 or not 0 <= start < end <= len(features):
        raise ValueError("Benchmark 2 requires lookback=1 and a nonempty section")
    if "label" in features or "time" in features or "row_id" in features:
        raise ValueError("Only anonymized features are allowed")
    scored = []
    for i in range(start, end):
        window = features.iloc[i:i+1].copy(deep=True).reset_index(drop=True)
        prediction = model.update(window, i - start)
        check_prediction(prediction, i - start)
        scored.append((i, prediction))
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--purge", type=int, default=0)
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 < args.val_frac < 1 or args.purge < 0 or args.lookback < 1:
        parser.error("Invalid split, purge, or lookback")
    package = args.package.resolve()
    manifest = validate_manifest(package)
    data = pd.read_csv(args.data)
    if "label" not in data:
        raise ValueError("Missing target column label")
    start = int(len(data) * (1 - args.val_frac))
    train_end = start - args.purge
    if train_end <= 0 or start >= len(data):
        raise ValueError("Insufficient rows for requested split and purge")
    features = data.drop(columns=["label"])
    # Supplied order is shuffled and has no temporal meaning.
    sys.path.insert(0, str(package))
    module_name, class_name = manifest["entrypoint"].split(":")
    module = importlib.import_module(module_name)
    if not Path(module.__file__).resolve().is_relative_to(package):
        raise ValueError("Entrypoint must be inside package")
    model = getattr(module, class_name)(str(package / manifest["artifacts_dir"]))
    model.reset(args.seed)
    scored = run_self_contained_section(
        model, features, start, len(data), args.lookback)
    predictions = [pred for _, pred in scored]
    score_start = start
    # Lazy import: replay-only consumers (the grading sandbox) must never
    # load sklearn/scipy, which can clash with a student-pinned numpy.
    if __package__:
        from .metrics import evaluate
    else:
        from metrics import evaluate
    result = evaluate(data["label"].iloc[score_start:].to_numpy(), predictions)
    result["split"] = {
        "train_end_exclusive": train_end,
        "validation_start": start,
        "purge": args.purge,
        "lookback": args.lookback,
        "warmup_rows": 0,
        "score_start": score_start,
        "n_predictions": len(predictions),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
