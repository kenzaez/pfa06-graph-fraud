import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLE = ROOT / "configs" / "protocole_confirmatoire.json"
REGISTRE = ROOT / "docs" / "registre_cohorte_confirmatoire.jsonl"


def sha_fichier(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def empreinte_cohorte(chemin, colonne_temps="step", colonne_id=None):
    df = pd.read_csv(chemin, usecols=[colonne_temps] + ([colonne_id] if colonne_id else []))
    e = {"fichier": Path(chemin).name, "sha256": sha_fichier(chemin), "lignes": int(len(df)),
         "temps_min": int(df[colonne_temps].min()), "temps_max": int(df[colonne_temps].max())}
    if colonne_id:
        h = hashlib.sha256("\n".join(map(str, sorted(df[colonne_id].astype(str)))).encode()).hexdigest()
        e["ids_sha256"] = h
    return e


def charger_protocole(chemin=None):
    return json.loads(Path(chemin or PROTOCOLE).read_text())


def hash_protocole(p):
    c = {k: v for k, v in p.items() if k != "gel"}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def geler(chemin=None, valide_par=None):
    p = charger_protocole(chemin)
    p["gel"] = {"statut": "gele", "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "valide_par": valide_par, "sha256_protocole": hash_protocole(p)}
    Path(chemin or PROTOCOLE).write_text(json.dumps(p, indent=2, ensure_ascii=False))
    ajouter_registre("gel_protocole", {"sha256_protocole": p["gel"]["sha256_protocole"], "valide_par": valide_par})
    return p


def verifier_gel(chemin=None):
    p = charger_protocole(chemin)
    g = p.get("gel", {})
    if g.get("statut") != "gele":
        return False, "protocole non gele"
    if g.get("sha256_protocole") != hash_protocole(p):
        return False, "le protocole a change depuis le gel"
    return True, "ok"


def ajouter_registre(evenement, details, chemin=None):
    chemin = Path(chemin) if chemin else REGISTRE
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ligne = {"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "evenement": evenement, **details}
    with open(chemin, "a") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne


def ouvrir_cohorte(chemin_donnees, protocole=None, **kw):
    ok, msg = verifier_gel(protocole)
    if not ok:
        raise RuntimeError("ouverture refusee : " + msg)
    e = empreinte_cohorte(chemin_donnees, **kw)
    ajouter_registre("empreinte_cohorte", e)
    return e
