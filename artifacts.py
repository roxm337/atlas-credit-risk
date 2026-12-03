import io
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import joblib

MODEL_DIR = Path(__file__).resolve().parent / "models"
FORMAT_VERSION = 1
MODEL_DEPENDENCIES = ("joblib", "numpy", "scikit-learn", "scipy")


def save_bundle(path: Path, model, metadata: dict) -> None:
    metadata = {
        **metadata,
        "format_version": FORMAT_VERSION,
        "dependencies": {package: version(package) for package in MODEL_DEPENDENCIES},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        with ZipFile(temporary, mode="w", compression=ZIP_DEFLATED) as bundle:
            bundle.writestr("metadata.json", json.dumps(metadata, indent=2, allow_nan=False))
            with bundle.open("model.joblib", "w") as serialized:
                joblib.dump(model, serialized)
        temporary.close()
        Path(temporary.name).chmod(0o644)
        Path(temporary.name).replace(path)


def load_bundle(path: Path, purpose: str, features: tuple[str, ...]):
    """Load only model bundles built and shipped with this application."""
    try:
        with ZipFile(path) as bundle:
            metadata = json.loads(bundle.read("metadata.json"))
            if (metadata["format_version"] != FORMAT_VERSION
                    or metadata["purpose"] != purpose
                    or tuple(metadata["features"]) != features):
                raise ValueError("incompatible model metadata")
            for package in MODEL_DEPENDENCIES:
                trained, installed = metadata["dependencies"][package], version(package)
                if trained != installed:
                    raise ValueError(f"{package} version mismatch (trained {trained}, installed {installed})")
            model = joblib.load(io.BytesIO(bundle.read("model.joblib")))
            if tuple(model.feature_names_in_) != features or tuple(model.classes_) != (0, 1):
                raise ValueError("incompatible estimator features or classes")
            return model, metadata
    except Exception as exc:
        raise RuntimeError(f"Cannot load {purpose} model bundle at {path}: {exc}") from exc
