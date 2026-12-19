from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def result_path(filename):
    folder = PROJECT_ROOT / "results"
    folder.mkdir(exist_ok=True)
    return folder / filename

def figure_path(filename):
    folder = PROJECT_ROOT / "visualizations"
    folder.mkdir(exist_ok=True)
    return folder / filename
