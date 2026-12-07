# Protocole S7 (version du 07/12/2026)

Ce protocole repond a l'expertise v6 (R2 a R6, R7, R8 a R10, R12, R13). Il fixe ce qu'on mesure et comment on le lit. Il est ecrit avant l'execution de E0+, de l'analyse d'erreurs, de l'audit de E2 et de la mesure des couts. Le flux d'alertes et la calibration des trois modeles existants (E0 B, E1, E2) ont ete calcules sur les predictions deja versionnees au moment ou le code a ete ecrit : leurs resultats sont dans la note S7 et dans le registre (consultation 5), et la lecture decrite plus bas n'a pas ete changee apres les avoir vus.

## 1. Statut du test

Le test (steps 595 a 743) a deja ete consulte quatre fois (registre). Tout ce qui est calcule dessus en S7 est rapporte, jamais utilise pour choisir : les reglages sont choisis sur la validation, les calibrateurs sont ajustes sur la validation, les seuils sont geles sur la validation. Une comparaison faite sur ce test est presentee comme exploratoire. Une confirmation demande une periode ou un jeu de donnees nouveau (R11, a organiser).

## 2. E0+ (R2)

* E0plus : type, montant, et l'unique variable `g_dest_a_historique` (le beneficiaire apparait, comme emetteur ou beneficiaire, dans une operation d'un step strictement avant). Aucune autre variable du graphe.
* E0plus_cpt : type, montant, `g_dest_entrant_n`, `g_dest_contreparties_dist`, `g_dest_a_historique` (compteurs du beneficiaire seuls).
* Meme population (TRANSFER et CASH_OUT), memes partitions, memes lignes, meme graine 42.
* Meme grille que E0 B et E1 (`configs/e0.json` : quatre strategies de desequilibre, profondeur 4, 6, 8, taux 0,05 et 0,1, arret anticipe 50 sur l'AP de validation). Choix sur la validation seulement. Pas de grille supplementaire, pas de reglage fait apres avoir vu le test.
* Le calcul de l'indicateur est verifie contre le graphe complet (`tests/test_s7.py`), et un evenement futur ne le change pas.

## 3. Comparaison appariee (R3, R4)

Modeles : E0 B, E0plus, E0plus_cpt, E1, E2, sur les memes identifiants de transaction (une assertion arrete le calcul si les lignes ou les etiquettes different). Mesures : AP sur la validation, le test, le test sans jour 31 ; AP par jour ; P@K et R@K par jour avec K = 100, 250, 500 ; correlation de rangs de Spearman ; ecart d'AP en retirant un jour a la fois (E0plus contre E0 B, E1 contre E0plus). Pas d'intervalle de confiance : six jours utiles ne suffisent pas.

Regle de lecture fixee a l'avance : un modele est dit meilleur qu'un autre si l'ecart d'AP est du meme signe sur la validation, sur le test avec et sans jour 31, et sur les six jours utiles du test pris un par un. Sinon on parle d'ecart non etabli.

## 4. Flux d'alertes (R8)

Trois politiques, toujours distinguees :

1. Top K de fin de journee : on classe toute la journee du test et on prend les K meilleures (c'est l'indicateur P@K et R@K deja utilise). C'est une mesure retrospective.
2. Seuil gele : le seuil est le n ieme meilleur score de la validation, avec n = K fois le nombre de jours de la validation. Il n'est plus change. Chaque transaction du test au dessus du seuil declenche une alerte, sans limite.
3. Flux avec capacite : memes alertes que la politique 2, mais la journee ne dispose que de K examens. Les transactions arrivent dans l'ordre (step, identifiant), chaque alerte consomme une unite, les alertes suivantes ne sont pas traitees. Le budget est remis a zero a chaque journee (jour = (step - 1) // 24 + 1). On note l'heure du step ou la capacite est epuisee, les alertes non traitees et les fraudes perdues par capacite ou parce qu'elles etaient sous le seuil.

K = 100, 250, 500. Le jour 31 (272 transactions, toutes frauduleuses) est garde dans le resultat principal et retire en diagnostic.

## 5. Calibration (R9)

Brier, erreur de calibration (ECE, 10 classes par quantiles), score moyen contre taux observe par jour et diagramme de fiabilite. Quatre versions du score :

* brut ;
* `prior` : correction du sous echantillonnage d'entrainement vers la prevalence de l'entrainement (cotes multipliees par le rapport des cotes) ;
* `prior_val` : meme correction vers la prevalence de la validation, periode precedant le test ;
* `isotone_val` : regression isotone ajustee sur la validation, appliquee au test.

Rien n'est ajuste sur le test. L'AP et les rangs se lisent sur les scores bruts : l'isotone cree des egalites.

## 6. Analyse d'erreurs (R13)

Sur le test, K = 250 : sous groupes par type (TRANSFER, CASH_OUT), beneficiaire nouveau ou connu, emetteur nouveau ou connu, classe de montant (quartiles calcules sur l'entrainement), jour, et type croise avec beneficiaire. Pour chaque modele : effectifs, taux de fraude, AP si defini, score moyen, alertes et fraudes du top K. Tableau de desaccord entre E0 B et E1 dans le top K. Exemples sans nom de compte : identifiant de ligne, jour, type, classes, rangs.

## 7. Audit de E2 (R6, R7)

Six variantes, taux d'apprentissage 0,003 et dimension 64 fixes (choix de S5), aucune recherche : graines 42, 43, 44 ; 4 voisins ; 16 voisins ; sans statistiques de contrepartie. Critere : AP de validation, complete par AP du test, P@250 et R@250, et le cout. Lecture fixee a l'avance : l'ecart de E2 avec E0 B sur la validation est compare a la dispersion entre graines ; plus petit que cette dispersion, on dit qu'il n'est pas distinguable du bruit.

## 8. Couts (R10)

Construction des entrees sur tout le flux de 6 362 620 transactions (une seule fois, repetition 1) : E0 B (colonnes), E0plus (indicateur seul), E1 (19 variables), E2 (variables du graphe puis voisinage de 8 operations). Memoire : pic des allocations Python mesure avec `tracemalloc` dans une passe separee. Entrainement, taille et inference de bout en bout : lus dans les fichiers de resultats des executions deja faites, donc pas forcement sur la meme machine ; la machine du notebook est decrite dans `reports/s7/machine.json`. Le cout par 1000 transactions additionne la construction amortie et l'inference.

## 9. Rejeu (R5, R12)

Le journal des tests de causalite et de S7 est enregistre dans `reports/s7/tests_log.txt`. `reports/manifest_s7.json` donne le commit, les versions des bibliotheques, l'empreinte des donnees, des configurations, des predictions, des modeles et des tableaux.
