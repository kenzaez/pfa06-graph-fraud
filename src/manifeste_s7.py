import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOSSIERS = ["reports/e0", "reports/e0plus", "reports/e1", "reports/e2", "reports/e2_audit", "reports/s7", "reports/s8", "reports/e2_budgets", "models"]
SUFFIXES = (".csv", ".gz", ".json", ".pt", ".joblib", ".png", ".txt")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def versions():
    out = {"python": sys.version.split()[0], "plateforme": platform.platform()}
    for nom in ["numpy", "pandas", "sklearn", "xgboost", "torch", "matplotlib"]:
        try:
            out[nom] = __import__(nom).__version__
        except ImportError:
            out[nom] = None
    return out


def construire(chemin_donnees=None, racine=None):
    racine = Path(racine) if racine else ROOT
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=racine, text=True).strip()
    except Exception:
        commit = None
    m = {"commit_git": commit, "versions": versions(),
         "donnees_sha256": sha(chemin_donnees) if chemin_donnees else None,
         "configs_sha256": {p.name: sha(p) for p in sorted((racine / "configs").glob("*.json"))},
         "sorties_sha256": {}}
    for d in DOSSIERS:
        for p in sorted((racine / d).rglob("*")):
            if p.is_file() and p.suffix in SUFFIXES:
                m["sorties_sha256"][p.relative_to(racine).as_posix()] = sha(p)
    return m


def main(chemin_donnees=None, racine=None):
    racine = Path(racine) if racine else ROOT
    m = construire(chemin_donnees, racine)
    (racine / "reports" / "manifest_s7.json").write_text(json.dumps(m, indent=2))
    return m
