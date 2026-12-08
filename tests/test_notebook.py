"""Run heart_failure.ipynb from top to bottom and check it reproduces the results in the README."""
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def run_notebook():
    nb = nbformat.read(ROOT / "heart_failure.ipynb", as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    return nb


def accuracies(nb):
    found = {}
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            text = out.get("text", "")
            m = re.search(r"Classification Report For (.+?) -.*?accuracy\s+([0-9.]+)", text, re.S)
            if m:
                found[m.group(1)] = float(m.group(2))
    return found


def test_notebook_runs_and_reproduces_the_accuracies():
    acc = accuracies(run_notebook())
    assert acc == {"Support Vector Machine": 0.78, "K-Nearest Neighbors": 0.72, "Logistic Regression": 0.84}
