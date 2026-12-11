import json
import subprocess
import sys
import zipfile
from pathlib import Path

from . import manifeste_s7

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src", "tests", "notebooks", "configs", "docs", "README.md", "requirements.txt"]
SORTIES = ["reports", "models"]


def verrou_pip():
    try:
        return subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    except Exception:
        return ""


def manifeste(chemin_donnees=None, racine=None):
    racine = Path(racine) if racine else ROOT
    m = manifeste_s7.construire(chemin_donnees, racine)
    m["verrou_pip"] = verrou_pip().splitlines()
    return m


def ecrire_manifeste(chemin_donnees=None, racine=None):
    racine = Path(racine) if racine else ROOT
    m = manifeste(chemin_donnees, racine)
    (racine / "reports" / "manifest_s8.json").write_text(json.dumps(m, indent=2))
    return m


def verifier(racine=None, chemin_manifeste=None):
    racine = Path(racine) if racine else ROOT
    p = Path(chemin_manifeste) if chemin_manifeste else racine / "reports" / "manifest_s8.json"
    m = json.loads(p.read_text())
    ecarts = []
    for rel, h in {**m["sorties_sha256"], **{f"configs/{k}": v for k, v in m["configs_sha256"].items()}}.items():
        f = racine / rel
        if not f.exists():
            ecarts.append((rel, "absent"))
        elif manifeste_s7.sha(f) != h:
            ecarts.append((rel, "empreinte differente"))
    return ecarts


def construire_archive(sortie, racine=None, avec_sorties=True):
    racine = Path(racine) if racine else ROOT
    elements = CODE + (SORTIES if avec_sorties else [])
    with zipfile.ZipFile(sortie, "w", zipfile.ZIP_DEFLATED) as z:
        for e in elements:
            base = racine / e
            if not base.exists():
                continue
            fichiers = [base] if base.is_file() else sorted(base.rglob("*"))
            for f in fichiers:
                if f.is_file() and "__pycache__" not in f.parts and ".git" not in f.parts and f.suffix != ".pyc":
                    z.write(f, f.relative_to(racine))
    return Path(sortie)
