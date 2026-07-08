"""Inspect the saved Iris classification model.

This script loads the saved joblib artifact and prints the model type,
pipeline steps, and a compact parameter summary.
"""

from pathlib import Path
import sys

import joblib


DEFAULT_MODEL_PATH = Path("models") / "svm_model.joblib"


def inspect_model(model_path: Path) -> None:
    """Load a saved model and print useful inspection details."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)

    print(f"Model file: {model_path}")
    print(f"Model type: {type(model)}")
    print("\nModel representation:")
    print(model)

    if hasattr(model, "named_steps"):
        print("\nPipeline steps:")
        for step_name, step_value in model.named_steps.items():
            print(f"- {step_name}: {type(step_value)}")

    print("\nParameters:")
    parameters = model.get_params()
    for key in sorted(parameters):
        print(f"{key}: {parameters[key]}")


def main() -> None:
    """Entry point for the model inspection utility."""
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL_PATH
    inspect_model(model_path)


if __name__ == "__main__":
    main()