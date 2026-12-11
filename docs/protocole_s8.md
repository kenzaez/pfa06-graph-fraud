# Protocole S8

Ecrit le 10/12/2026, avant de lancer le notebook 08. Il repond a l'expertise du bilan S7 (rapport du 08/12/2026, actions A1 a A8).

## Ce qui est fait dans le code

| Action | Quoi | Fichier |
|---|---|---|
| A3 | Test d'invariance : le score d'une cible ne change pas quand on modifie ou supprime ou ajoute des lignes au step de la cible et apres (sauf la cible), ni quand on retourne toutes les etiquettes. Sur E1 (19 variables), l'indicateur d'E0+ et les entrees d'E2 (voisins, ecart de temps, masque, attributs d'arete). | `src/causalite_audit.py` |
| A4 | Baseline quatre cellules : taux lisses sur l'entrainement (force 20), ordre fige sur la validation. Variante douze cellules avec le montant en trois tranches. MLP sans agregation : `MLP_xe` (type, log montant), `MLP_hist` (plus les huit statistiques d'historique de l'origine et du destinataire de la transaction). | `src/quatre_cellules.py`, `src/mlp_transactionnel.py` |
| A5 | E2 avec budgets fixes : trois variantes, cinq graines, meme grille, choix de la variante sur la moyenne d'AP de validation. | `configs/e2_budget.json`, `src/e2_budgets.py` |
| A7 | Ecarts d'AP apparies par jour, bootstrap par blocs (jours), permutation de signes exacte, marge pratique 0,01. Lecture : une absence de significativite n'est pas une equivalence. Alerte quand il y a moins de dix blocs. | `src/blocs.py` |
| A1 | Manifeste (empreintes, versions, verrou pip), verification des empreintes, archive du depot. | `src/archive.py` |
| A2 / A8 | Protocole confirmatoire a geler, empreinte de la cohorte avant ouverture, registre date. L'ouverture est refusee tant que le protocole n'est pas gele. | `configs/protocole_confirmatoire.json`, `src/gel.py` |

## Regles de lecture

* Les ecarts par jour sont descriptifs. Il y a six jours utiles dans le test et sept en validation, donc le bootstrap par blocs est fragile et le tableau le dit.
* Un modele n'est jamais choisi sur le test. Pour E2, la variante est choisie sur la moyenne de l'AP de validation sur les cinq graines.
* E0+ reste la reference renforcee, E0 B la reference minimale, E1 la reference relationnelle complete, E2 l'architecture experimentale.

## Ce qui n'est pas fait

* Pas de nouvelle cohorte : elle n'existe pas encore. Le choix (nouveau corpus de transferts, ou nouvelle realisation PaySim avec graine independante) est a valider avec le prof.
* Pas de rejeu independant : c'est le prof ou un tiers qui doit le faire a partir de l'archive.
* Les budgets d'optimisation d'E2 sont proposes, pas encore valides par le prof.
