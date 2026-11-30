import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import e0
from .features import SPLITS, population

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "e2"
MODELS = ROOT / "models" / "e2"
TYPES = SPLITS["history_types"]
STATS = ["entrant_n", "entrant_somme", "sortant_n", "sortant_somme", "entrant_n24", "sortant_n24",
         "contreparties_dist", "a_historique"]
BIG = 1 << 12
GRILLE = {"lr": [0.001, 0.003], "hidden": [32, 64]}
DEFAUT = {"K": 8, "taux_cible": 0.1, "batch": 512, "max_epochs": 40, "patience": 5, "dropout": 0.1,
          "weight_decay": 1e-5, "voisin_stats": True, "seed": 42}


def evenements(d):
    codes, _ = pd.factorize(pd.concat([d.nameOrig, d.nameDest], ignore_index=True))
    n = len(d)
    o, de = codes[:n].astype(np.int64), codes[n:].astype(np.int64)
    step = d.step.to_numpy().astype(np.int64)
    assert step.max() < BIG
    acct = np.concatenate([o, de])
    stp = np.concatenate([step, step])
    edge = np.concatenate([np.arange(n), np.arange(n)])
    role = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
    ordre = np.lexsort((edge, stp, acct))
    return {"o": o, "d": de, "step": step, "acct": acct[ordre], "stp": stp[ordre],
            "edge": edge[ordre], "role": role[ordre], "cle": acct[ordre] * BIG + stp[ordre]}


def voisins(ev, cible_edge, K):
    n = len(ev["o"])
    res = {}
    for nom, acct in (("o", ev["o"]), ("d", ev["d"])):
        a = acct[cible_edge]
        t = ev["step"][cible_edge]
        pos = np.searchsorted(ev["cle"], a * BIG + t, side="left")
        debut = np.searchsorted(ev["cle"], a * BIG, side="left")
        cols = pos[:, None] - np.arange(1, K + 1)[None, :]
        ok = cols >= debut[:, None]
        res[nom] = np.where(ok, cols, -1).astype(np.int64)
    return res


def table_evenements(d, ev, voisin_stats=True):
    n = len(d)
    edge, role = ev["edge"], ev["role"]
    montant = np.log1p(d.amount.to_numpy().astype(np.float64))[edge]
    cats = pd.Categorical(d.type.astype(str), categories=TYPES).codes
    onehot = np.eye(len(TYPES), dtype=np.float32)[cats][edge]
    cols = [montant[:, None].astype(np.float32), onehot, role[:, None].astype(np.float32)]
    if voisin_stats:
        sd = np.stack([d[f"g_dest_{c}"].to_numpy() for c in STATS], axis=1)
        so = np.stack([d[f"g_orig_{c}"].to_numpy() for c in STATS], axis=1)
        contre = np.where((role == 0)[:, None], sd[edge], so[edge])
        cols.append(np.log1p(np.maximum(contre, 0)).astype(np.float32))
    return np.concatenate(cols, axis=1).astype(np.float32)


def attributs_arete(d):
    cats = pd.Categorical(d.type.astype(str), categories=TYPES).codes
    onehot = np.eye(len(TYPES), dtype=np.float32)[cats]
    return np.concatenate([onehot, np.log1p(d.amount.to_numpy().astype(np.float64))[:, None].astype(np.float32)], axis=1)


def construire(d, K=8, voisin_stats=True):
    d = d.reset_index(drop=True)
    ev = evenements(d)
    return {"ev": ev, "F": table_evenements(d, ev, voisin_stats), "XE": attributs_arete(d), "step": ev["step"], "K": K}


def charger_modele(torch):
    nn = torch.nn

    class Modele(nn.Module):
        def __init__(self, fe, xe, hidden, dropout):
            super().__init__()
            self.msg = nn.Sequential(nn.Linear(fe + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.compte = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU())
            self.tete = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden + xe, hidden), nn.ReLU(),
                                      nn.Linear(hidden, 1))

        def encoder(self, feats, dt, masque):
            x = torch.cat([feats, dt[..., None]], dim=-1)
            m = self.msg(x) * masque[..., None]
            n = masque.sum(1, keepdim=True)
            moy = m.sum(1) / n.clamp(min=1)
            return self.compte(torch.cat([moy, torch.log1p(n)], dim=-1))

        def forward(self, fo, dto, mo, fd, dtd, md, xe):
            h = torch.cat([self.encoder(fo, dto, mo), self.encoder(fd, dtd, md), xe], dim=-1)
            return self.tete(h).squeeze(-1)

    return Modele


def lot(g, nb_o, nb_d, edge_ids, torch, dev):
    F, XE, step = g["F"], g["XE"], g["step"]
    t = step[edge_ids]
    out = []
    for nb in (nb_o, nb_d):
        pos = nb
        m = pos >= 0
        p = np.where(m, pos, 0)
        feats = F[p]
        step_ev = g["ev"]["stp"][p]
        dt = np.log1p(np.maximum(t[:, None] - step_ev, 0)).astype(np.float32)
        out += [torch.from_numpy(feats).to(dev), torch.from_numpy(dt).to(dev), torch.from_numpy(m.astype(np.float32)).to(dev)]
    out.append(torch.from_numpy(XE[edge_ids]).to(dev))
    return out


def predire(modele, g, nbs, edge_ids, torch, dev, bs=8192):
    modele.eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(edge_ids), bs):
            e = edge_ids[i:i + bs]
            b = lot(g, nbs["o"][i:i + bs], nbs["d"][i:i + bs], e, torch, dev)
            res.append(torch.sigmoid(modele(*b)).cpu().numpy())
    return np.concatenate(res) if res else np.array([])


def entrainer(g, nbs, ids, y, parts, params, hp, torch, dev):
    from sklearn.metrics import average_precision_score
    Modele = charger_modele(torch)
    torch.manual_seed(params["seed"])
    rng = np.random.default_rng(params["seed"])
    fe = g["F"].shape[1]
    m = Modele(fe, g["XE"].shape[1], hp["hidden"], params["dropout"]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=params["weight_decay"])
    perte = torch.nn.BCEWithLogitsLoss()
    tr = np.where(parts == "train")[0]
    va = np.where(parts == "val")[0]
    pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
    n_neg = int(len(pos) * (1 - params["taux_cible"]) / params["taux_cible"])
    sous = lambda a: {k: v[a] for k, v in nbs.items()}
    meilleur, etat, sans_gain, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(params["max_epochs"]):
        m.train()
        sel = np.concatenate([pos, rng.choice(neg, size=min(n_neg, len(neg)), replace=False)])
        rng.shuffle(sel)
        for i in range(0, len(sel), params["batch"]):
            s = sel[i:i + params["batch"]]
            b = lot(g, sous(s)["o"], sous(s)["d"], ids[s], torch, dev)
            yy = torch.from_numpy(y[s].astype(np.float32)).to(dev)
            opt.zero_grad()
            perte(m(*b), yy).backward()
            opt.step()
        sv = predire(m, g, sous(va), ids[va], torch, dev)
        ap = float(average_precision_score(y[va], sv))
        hist.append(ap)
        if ap > meilleur:
            meilleur, sans_gain = ap, 0
            etat = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            sans_gain += 1
            if sans_gain >= params["patience"]:
                break
    m.load_state_dict(etat)
    return m, {"ap_val": meilleur, "epoques": len(hist), "temps_fit_s": time.time() - t0}


def evaluer(d, pop="population_principale", params=None, grille=None, dossier=None):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    params = {**DEFAUT, **(params or {})}
    grille = grille or GRILLE
    out = Path(dossier) if dossier else OUT
    out.mkdir(parents=True, exist_ok=True)
    (MODELS if dossier is None else out).mkdir(parents=True, exist_ok=True)
    d = d.reset_index(drop=True)
    sub = population(d, pop)
    ids = sub.index.to_numpy()
    g = construire(d, params["K"], params["voisin_stats"])
    nbs = voisins(g["ev"], ids, params["K"])
    y = sub.isFraud.to_numpy().astype(int)
    parts = sub.partition.to_numpy()
    essais, meilleur = [], None
    for lr in grille["lr"]:
        for h in grille["hidden"]:
            m, info = entrainer(g, nbs, ids, y, parts, params, {"lr": lr, "hidden": h}, torch, dev)
            essais.append({"lr": lr, "hidden": h, **info})
            if meilleur is None or info["ap_val"] > meilleur[1]["ap_val"]:
                meilleur = (m, {"lr": lr, "hidden": h, **info})
    pd.DataFrame(essais).to_csv(out / "selection_e2.csv", index=False)
    m, choix = meilleur
    va = np.where(parts == "val")[0]
    sv = predire(m, g, {k: v[va] for k, v in nbs.items()}, ids[va], torch, dev)
    seuil = e0.seuil_budget(sv, sub.day.iloc[va], e0.CFG["budget_seuil_K"])
    lignes, preds, jours = [], {}, []
    chemin = out / "e2_graphsage.pt"
    torch.save(m.state_dict(), chemin)
    taille = chemin.stat().st_size / 1024
    cpu_ids = ids[np.where(parts == "val")[0][:1000]]
    nb1000 = {k: v[np.where(parts == "val")[0][:1000]] for k, v in nbs.items()}
    t0 = time.time()
    for _ in range(3):
        predire(m, g, nb1000, cpu_ids, torch, dev)
    latence = (time.time() - t0) / 3 * 1000 * 1000 / max(len(cpu_ids), 1)
    for part, mask in [("val", parts == "val"), ("test", parts == "test"),
                       ("test_sans_jour31", (parts == "test") & (sub.day.to_numpy() < 31))]:
        w = np.where(mask)[0]
        s = predire(m, g, {k: v[w] for k, v in nbs.items()}, ids[w], torch, dev)
        row = e0.metriques(y[w], s, sub.day.to_numpy()[w], seuil, idx=sub.index.to_numpy()[w])
        row.update({"modele": "GraphSAGE", "scenario": "E2", "population": pop, "partition": part,
                    "temps_fit_s": choix["temps_fit_s"], "latence_ms_1000tx": latence, "taille_modele_ko": taille})
        lignes.append(row)
        if part in ("val", "test"):
            preds[part] = pd.DataFrame({"idx": sub.index.to_numpy()[w], "step": sub.step.to_numpy()[w],
                                        "day": sub.day.to_numpy()[w], "partition": part, "y": y[w], "score_GraphSAGE": s})
        if part == "test":
            aj = e0.ap_par_jour(pd.DataFrame({"day": sub.day.to_numpy()[w], "y": y[w], "score": s}))
            aj.insert(0, "modele", "GraphSAGE")
            jours.append(aj)
    pd.concat(preds.values()).to_csv(out / f"predictions_E2_{pop}.csv.gz", index=False, float_format="%.10g")
    tab = pd.DataFrame(lignes)
    tab.to_csv(out / "resultats_e2.csv", index=False)
    pd.concat(jours).to_csv(out / "ap_par_jour_test_e2.csv", index=False)
    cfg = {**params, **choix, "device": dev, "grille": grille}
    (out / "config_choisie_e2.json").write_text(json.dumps(cfg, indent=2, default=float))
    return tab, cfg


def main(d, params=None, grille=None):
    return evaluer(d, "population_principale", params, grille)
