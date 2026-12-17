"""Save the exact package versions in use, so the deployed app loads the models correctly.

Run from the project folder:   python src/write_requirements.py
"""
import platform
from importlib.metadata import PackageNotFoundError, version

from config import ROOT

APP = ["numpy", "pandas", "scikit-learn", "joblib", "altair", "streamlit"]
TRAINING = ["matplotlib", "tensorflow", "keras"]


def pinned(names):
    lines, missing = [], []
    for name in names:
        try:
            lines.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            missing.append(name)
    if missing:
        raise SystemExit(f"Not installed: {', '.join(missing)}. Run: pip install {' '.join(missing)}")
    return lines


def main():
    app = pinned(APP)
    (ROOT / "requirements.txt").write_text("\n".join(app) + "\n")
    training = ["-r requirements.txt", *pinned(TRAINING)]
    (ROOT / "requirements-training.txt").write_text("\n".join(training) + "\n")
    print("requirements.txt (dashboard):", *app, sep="\n  ")
    print("requirements-training.txt adds:", *training[1:], sep="\n  ")
    print(f"Python to choose when deploying: {'.'.join(platform.python_version_tuple()[:2])}")


if __name__ == "__main__":
    main()
