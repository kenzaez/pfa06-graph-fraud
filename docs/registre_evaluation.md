# Registre d'evaluation et de consultation du test

Ce registre sert a savoir ce qui a ete regarde sur le test, quand, et ce qui est gele avant E1 et E2. Il est mis a jour a chaque consultation.

## 1. Consultations du test deja faites

| N | Moment | Quoi | Resultats vus | Decision prise depuis |
|---|--------|------|---------------|------------------------|
| 1 | S3, novembre 2026, avant l'avis du 17/11 | E0 : XGBoost et regression logistique, scenarios A et B, populations principale et secondaire, tous les indicateurs de `reports/e0/resultats_e0.csv`, matrices au seuil gele, AP par jour, sans jour 31 | AP test XGBoost A 0,9996 et B 0,3437, regression logistique A 0,2572 et B 0,1149 | Scenario B retenu comme reference principale pour E1 et E2 |
| 2 | S3 bis, notebook 04 | Rejeu de E0 avec sauvegarde des scores, top K quotidien corrige, AP sans un jour, calibration, ablation du solde | Rejeu identique (memes AP, ecart maximal 0,0). Ablation XGBoost sur le test : type et montant 0,3375, avec `oldbalanceOrg` 0,9552, avec les deux variables derivees 0,9996. Calibration XGBoost B : score moyen 0,0146 pour un taux observe de 0,0323 | Aucune |
| 3 | S4, 30/11/2026, notebook 05 sur Kaggle | E1 : XGBoost B plus 19 variables causales du graphe, memes lignes que E0 B, AP globale, par jour, selon l'historique | AP test XGBoost 0,5486 contre 0,3437 pour E0 B (sans jour 31 : 0,5262 contre 0,3283), regression logistique 0,3205 contre 0,1149. Gain positif sur les six jours utiles. Reglages E1 choisis sur la validation : sous echantillonnage 10 %, profondeur 6, taux 0,1, 38 arbres | Aucune. Ablation par groupe de variables prevue en S5 avant toute conclusion sur l'origine du gain |
| 4 | S5, 01/12/2026, notebook 06 | Ablation de E1 par groupe de variables (trois graines) et E2 : GraphSAGE causal, reglages choisis sur la validation (grille de 4), memes lignes, AP globale, par jour, budgets | AP test E2 0,3668 (validation 0,2593), contre 0,3437 pour E0 B et 0,5486 pour E1. Ablation : un seul indicateur (le beneficiaire a un historique) donne AP test 0,5374 contre 0,5489 pour E1 | Aucune. Reglages de E2 choisis avant de voir le test. Ajouter une reference XGBoost avec le seul indicateur avant de juger E2 |
| 5 | S7, 07/12/2026, predictions deja versionnees de E0 B, E1, E2 | Flux d'alertes (top K de fin de journee, seuil gele, flux avec capacite) et calibration (brute, corrigee du sous echantillonnage, isotone ajustee sur la validation), par jour, avec et sans jour 31 | Rappel a K = 250 en flux : E1 0,452, E2 0,331, E0 B 0,271 (top K de fin de journee : 0,607, 0,524, 0,450). Capacite epuisee un seul jour (jour 29). Score moyen brut sur le test : E0 B 0,0146, E1 0,0924, E2 0,0499 pour un taux observe de 0,0323 | Aucune. Aucun reglage ni seuil n'a ete choisi sur le test : seuils et calibrateurs ajustes sur la validation |
| 6 | S7, 08/12/2026, notebook 07 : E0+ (deux variantes), comparaison appariee a cinq modeles, erreurs par sous groupe, audit de E2 (six variantes), flux et calibration refaits a cinq modeles | AP, P@K, R@K par jour et globaux, ecart par retrait d'un jour, flux avec capacite, calibration, erreurs par type et beneficiaire, couts | E0+ (indicateur seul) AP test 0,5520 contre 0,5486 pour E1 et 0,3437 pour E0 B ; E2 entre 0,3228 et 0,3668 selon la graine ; dans les TRANSFER, E0 B a une AP de 0,149 contre 0,506 pour E0+ | Aucune. Reglages de E0+ choisis sur la validation avec la grille de E0 B et E1 (strategie naturelle avec poids pour E0+, sous echantillonnage 10 % pour la variante avec compteurs). Variantes de E2 a reglages fixes |

Le test n'est donc plus un test dont aucun resultat n'est connu pour E0, E1 ni E2. Toute comparaison faite sur ce test est exploratoire.

## 2. Ce qui est gele pour E1 et E2

* Scenario d'entrees : B uniquement (type, montant et agregats de graphe calcules sur le passe). Aucun solde, aucune variable derivee du solde.
* Partitions : celles de `configs/splits.json`, steps 1 a 445, 446 a 594, 595 a 743.
* Population principale : TRANSFER + CASH_OUT. Population secondaire : tous les types, memes reglages.
* Grille d'hyperparametres : celle de `configs/e0.json` (profondeur 4, 6, 8, taux d'apprentissage 0,05 et 0,1, quatre strategies de desequilibre, arret anticipe 50 sur la validation).
* Regle de selection : voir fiche protocole version 2.
* Choix a faire sur la validation seulement. Le test est evalue une fois par configuration finale, apres gel de la configuration.
* Si un choix est modifie apres avoir regarde les scores de test d'E0, E1 ou E2, la comparaison concernee est declaree exploratoire dans la note.

## 3. Regles de construction des variables relationnelles (E1)

* Les agregats d'une transaction au step t n'utilisent que les evenements des steps strictement avant t. Les transactions du meme step ne se voient pas entre elles et sont scorees avant d'etre ajoutees a l'etat.
* L'arete cible n'entre jamais dans son propre voisinage.
* Les etiquettes des voisins ne sont pas utilisees, car leur disponibilite au moment de la decision n'est pas etablie.
* L'historique peut etre mis a jour dans l'ordre chronologique a travers validation et test avec les evenements passes seulement, sans reajuster le modele.
* Comptes sans historique : variables relationnelles absentes (valeur manquante) plus un indicateur d'historique, et resultats decomposes selon l'existence d'un historique d'emetteur et de beneficiaire, avec les effectifs.
* Tests de causalite a ecrire avant le premier entrainement de E1 (`tests/test_causalite.py`) :
  1. ajouter un evenement futur ne change pas les variables d'un evenement passe ;
  2. permuter les lignes d'un meme step ne change ni les variables ni les scores, a modele fixe ;
  3. un compte nouveau a des variables relationnelles vides ;
  4. aux frontieres des partitions, la premiere transaction de validation ou de test n'utilise que des evenements anterieurs ;
  5. les agregats sur de petites trajectoires sont verifies a la main.

## 4. Plan de comparaison

* E0 B contre E1 B sur les memes transactions, puis E1 contre E2 a information et support aussi proches que possible, avec la portee du voisinage, le budget d'entrainement et la regle de repli sans voisins declares a l'avance.
* Ecarts apparies par jour, avec et sans le jour 31, avec le retrait de chaque jour.
* Cout complet : construction des variables, entrainement, inference de bout en bout.
* Resultat nul ou gain limite a certains comptes : tous deux acceptables et rapportes tels quels.

## 5. S7 (protocole du 07/12/2026)

* `docs/protocole_s7.md` fixe avant execution : E0+ avec la meme grille que E0 B et E1, la regle de lecture d'un ecart (meme signe sur validation, test avec et sans jour 31 et les six jours utiles), les trois politiques d'alerte, les versions de calibration, les sous groupes d'erreurs, les six variantes de l'audit de E2 et la regle de lecture de la dispersion entre graines.
* Aucun reglage de E0+ n'est choisi sur le test. Les calibrateurs et les seuils sont ajustes sur la validation seulement.
* Les resultats du flux et de la calibration de E0 B, E1 et E2 avaient ete calcules quand le protocole a ete ecrit : ils sont declares dans la consultation 5. La consultation 6 (08/12/2026) regroupe E0+, la comparaison appariee, les erreurs et l'audit de E2, et refait le flux et la calibration a cinq modeles.

## 6. S8 (protocole du 10/12/2026, apres l'expertise du bilan S7)

* `docs/protocole_s8.md` fixe avant execution : baseline a quatre cellules (et variante a douze cellules avec le montant), MLP transactionnel sans agregation (deux variantes), budgets d'optimisation de E2 (trois variantes, cinq graines, choix sur validation seulement), ecarts d'AP apparies par jour avec bootstrap par blocs et permutation de signes, marge pratique de 0,01.
* Consultation 7 (a dater au lancement du notebook 08) : les nouveaux modeles (cellules, MLP, variantes de E2) produisent des scores de test, et la comparaison relit les predictions de test des modeles de S7. Elle est declaree exploratoire comme les six premieres. Aucun reglage n'est choisi sur le test.
* L'ancien test ne peut pas redevenir vierge. L'evaluation confirmatoire (A8) est reservee a une nouvelle cohorte, protocole dans `configs/protocole_confirmatoire.json`, a geler apres validation du prof. Gel et ouverture passent par `src/gel.py` et le registre `docs/registre_cohorte_confirmatoire.jsonl`.
