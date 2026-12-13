import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src import archive, blocs, causalite_audit, e2_budgets, gel, graphe_causal, quatre_cellules
from src.features import prepare
from test_s7 import jeu


def test_audit_causalite_e1_e2_indicateur():
    df = jeu(1200)
    cibles = np.random.default_rng(0).choice(df.index.to_numpy(), 12, replace=False)
    t = causalite_audit.audit(df, cibles, graine=1)
    assert t[["e1_invariant", "indicateur_invariant", "e2_invariant"]].all().all()
    assert causalite_audit.etiquettes_sans_effet(df, cibles)


def test_audit_detecte_une_fuite():
    df = jeu(1200)
    rng = np.random.default_rng(0)

    def fuite(x, i):
        t = x.loc[i, "step"]
        return float(((x.nameDest == x.loc[i, "nameDest"]) & (x.step >= t)).sum())

    cibles = df.index[100:1000:90]
    assert any(fuite(df, c) != fuite(causalite_audit.perturber(df, c, rng), c) for c in cibles)


def test_perturbation_ne_touche_pas_le_passe():
    df = jeu(1200)
    c = df.index[len(df) // 2]
    mod = causalite_audit.perturber(df, c, np.random.default_rng(3))
    t = df.loc[c, "step"]
    a = df[df.step < t].drop(columns=[]).sort_index()
    b = mod[mod.step < t].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_quatre_cellules_formule_ap_et_scoring():
    df = jeu(8000)
    d = graphe_causal.ajouter(prepare(df))
    res, p, mod = quatre_cellules.main(d)
    assert len(mod["score"]) == 4
    assert set(p.partition) == {"train", "val", "test"}
    sub = p[p.partition == "test"]
    g = sub.groupby("score").y.agg(["count", "sum"])
    assert abs(quatre_cellules.formule_ap(g["count"], g["sum"], g.index) - res.test.iloc[0]) < 1e-9


def test_quatre_cellules_ordre_fige_sur_validation_pas_sur_test():
    df = jeu(8000)
    d = graphe_causal.ajouter(prepare(df))
    mod = quatre_cellules.ajuster(d)
    d2 = d.copy()
    d2.loc[d2.partition == "test", "isFraud"] = 1 - d2.loc[d2.partition == "test", "isFraud"]
    mod2 = quatre_cellules.ajuster(d2)
    assert mod["score"] == mod2["score"]


def test_blocs_decisions():
    pj = pd.DataFrame({"day": range(25, 31), "ap_A": [0.3] * 6, "ap_B": [0.3, 0.31, 0.29, 0.3, 0.3, 0.3]})
    r = blocs.comparer(pj, "A", "B", n=2000)
    assert r["blocs"] == 6 and r["alerte"]
    assert "sous la marge" in r["decision"] or "indecis" in r["decision"]
    pj2 = pd.DataFrame({"day": range(25, 31), "ap_A": [0.3] * 6, "ap_B": [0.5, 0.52, 0.49, 0.51, 0.5, 0.53]})
    r2 = blocs.comparer(pj2, "A", "B", n=2000)
    assert r2["decision"].startswith("B meilleur que A") and r2["p_permutation_signes"] == pytest.approx(2 / 64)


def test_gel_et_registre(tmp_path):
    p = tmp_path / "p.json"
    p.write_text((ROOT / "configs" / "protocole_confirmatoire.json").read_text())
    ok, _ = gel.verifier_gel(p)
    assert not ok
    with pytest.raises(RuntimeError):
        gel.ouvrir_cohorte(tmp_path / "x.csv", protocole=p)
    gel.REGISTRE = tmp_path / "reg.jsonl"
    gel.geler(p, valide_par="test")
    assert gel.verifier_gel(p)[0]
    c = json.loads(p.read_text())
    c["gain_minimal_pertinent_ap"] = 0.5
    p.write_text(json.dumps(c))
    assert not gel.verifier_gel(p)[0]


def test_empreinte_cohorte(tmp_path):
    f = tmp_path / "c.csv"
    pd.DataFrame({"step": [1, 2, 3], "id": ["a", "b", "c"]}).to_csv(f, index=False)
    e = gel.empreinte_cohorte(f, colonne_id="id")
    assert e["lignes"] == 3 and e["temps_max"] == 3 and len(e["sha256"]) == 64


def test_archive_manifeste_et_verification(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports" / "s7").mkdir(parents=True)
    (tmp_path / "configs" / "a.json").write_text("{}")
    (tmp_path / "reports" / "s7" / "r.csv").write_text("a\n1\n")
    archive.ecrire_manifeste(racine=tmp_path)
    assert archive.verifier(tmp_path) == []
    (tmp_path / "reports" / "s7" / "r.csv").write_text("a\n2\n")
    assert archive.verifier(tmp_path) == [("reports/s7/r.csv", "empreinte differente")]
    z = archive.construire_archive(tmp_path / "a.zip", racine=tmp_path)
    assert z.exists()


def test_config_budgets_e2():
    assert len(e2_budgets.CFG["graines"]) >= 5
    assert e2_budgets.CFG["decision"] == "validation uniquement"


def test_mlp_sans_agregation_tourne():
    torch = pytest.importorskip("torch")
    from src import mlp_transactionnel
    df = jeu(6000)
    d = graphe_causal.ajouter(prepare(df))
    for h in (False, True):
        res, cfg, p = mlp_transactionnel.evaluer(d, h, {"max_epochs": 3, "patience": 2},
                                                 {"lr": [0.003], "hidden": [16]})
        assert 0 <= res["test"] <= 1 and set(p.partition) == {"val", "test"}


def test_ap_par_jour_partitions():
    t = pd.DataFrame({"day": [19, 19, 19, 19, 26, 26, 26, 26], "y": [0, 1, 0, 1, 0, 1, 0, 0],
                      "partition": ["val"] * 4 + ["test"] * 4, "M": [0.1, 0.9, 0.2, 0.3, 0.1, 0.8, 0.2, 0.3]})
    v = blocs.ap_par_jour(t, ["M"], "val")
    assert list(v.day) == [19] and v.ap_M.iloc[0] > 0
