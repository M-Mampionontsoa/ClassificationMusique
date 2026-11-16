# Bloc C : optimisation et expériences

Ce document décrit le travail du membre C : la boucle d'apprentissage, la
comparaison des taux d'apprentissage et du momentum, et l'étude de la
convergence. Il complète le `README.md` du membre B (réseau et
rétropropagation). Le réseau lui-même (`src/network.py`) n'est pas modifié.

## Ce que fait ce bloc

Le réseau de B calcule le coût et les gradients. Mon code utilise ces
gradients pour mettre à jour les poids et les biais, puis compare plusieurs
façons d'apprendre dans des conditions identiques.

## Fichiers ajoutés

```text
src/optimisation.py          # boucle d'apprentissage (descente simple + momentum)
src/experiences.py           # lance les expériences, sauve les CSV et les courbes
resultats/experiences/       # CSV et images produits par experiences.py
rapport/partie_C.tex         # ma partie du rapport
README_C.md                  # ce fichier
```

## Ce que j'utilise du code de B

| Élément de `src/network.py`          | Usage dans mon code                         |
| ------------------------------------ | ------------------------------------------- |
| `ReseauNeurones(57, n_cache, 10, graine)` | création d'un réseau avec des poids de départ reproductibles |
| `W1`, `b1`, `W2`, `b2`               | paramètres modifiés en place                |
| `retropropagation(X, Y)`             | renvoie `(gradients, perte)`                |
| `propagation_avant(X)[3]`            | sorties `a2`, pour mesurer coût et précision |
| `predire(X)`                         | prédictions pour la précision de test       |
| `cout(a, y)`, `one_hot(y)`           | fonctions de coût et d'encodage             |

Je n'utilise pas la méthode `entrainer` de B : j'ai écrit ma propre boucle
pour pouvoir la réutiliser et la comparer dans les expériences.

## Boucle d'apprentissage

Mise à jour utilisée (`src/optimisation.py`) :

```text
v     <- momentum * v + gradient
theta <- theta - eta * v
```

Avec `momentum = 0`, c'est la descente de gradient simple. La vitesse `v` est
créée une seule fois avant l'entraînement. Elle est remise à zéro au début de
chaque nouvelle expérience.

Cette formule est équivalente à celle de B (`v <- mu*v - eta*g`, `w <- w + v`)
en posant `v_B = -eta * v`.

À chaque époque :

1. les 787 morceaux sont mélangés ;
2. on les découpe en mini-lots de 64 (13 mises à jour par époque) ;
3. le coût et la précision sont mesurés à la fin de l'époque, sur tout le
   jeu d'apprentissage.

Si le coût n'est plus fini (`NaN` ou `inf`), l'entraînement s'arrête : on
considère que l'essai a divergé.

## Installation et exécution

Python 3.10+ et NumPy, comme pour B. Matplotlib est nécessaire pour tracer
les courbes (outil de visualisation, pas de machine learning) :

```bash
.venv/bin/pip install matplotlib
```

Ajouter `matplotlib` à `requirements.txt`. Lancer depuis la racine du projet :

```bash
.venv/bin/python -m src.experiences
```

## Protocole expérimental

Pour que les comparaisons soient justes :

- mêmes données (celles de A) ;
- même nombre d'époques et même taille de mini-lot (64) ;
- même graine (42) : mêmes poids de départ et même ordre des mini-lots ;
- un seul paramètre change d'une expérience à l'autre ;
- le coût est toujours mesuré de la même façon (fin d'époque, jeu complet).

| Expérience             | Paramètre qui varie          | Valeurs                    | Sortie                            |
| ---------------------- | ---------------------------- | -------------------------- | --------------------------------- |
| 1. Taux d'apprentissage | `eta` (momentum = 0)         | 0,001 ; 0,01 ; 0,1 ; 0,5 ; 1,0 | `exp1_taux_apprentissage.csv/.png` |
| 2. Momentum            | `momentum` (eta = 0,1)       | 0 ; 0,5 ; 0,9              | `exp2_momentum.csv/.png`          |
| 3. Taille du réseau    | `n_cache` (eta = 0,5)        | 8 ; 16 ; 32 ; 64 ; 128     | `exp3_taille_reseau.csv/.png`     |

Chaque CSV contient : nom, eta, momentum, taille cachée, coût final,
précision train, précision test, durée.

La précision de test est indicative. L'évaluation officielle (précision,
matrice de confusion) est la partie du membre A.

## Vérification de ma boucle

Avant les expériences, je vérifie que ma boucle reproduit celle de B :

- [ ] lancer `entrainer(..., eta=0.5, momentum=0.0, epoques=800, graine=42)` ;
- [ ] comparer avec les résultats de B : coût final 0,030815, précision
      d'apprentissage 84,75 % (README de B, section 12) ;
- [ ] vérifier que le coût diminue sur 20 époques.

Les résultats doivent être les mêmes, car la graine, l'initialisation, l'ordre
des mini-lots et la formule de mise à jour sont identiques.

## Résultats

À remplir après avoir lancé les expériences. Je ne note rien ici avant.

| Méthode         | eta | momentum | Coût final | Préc. train | Préc. test | Temps (s) |
| --------------- | --: | -------: | ---------: | ----------: | ---------: | --------: |
| Descente simple |     |          |            |             |            |           |
| Momentum        |     |          |            |             |            |           |
| Momentum        |     |          |            |             |            |           |

Observations (à écrire d'après les courbes) :

- Taux d'apprentissage :
- Momentum :
- Taille du réseau :
- Convergence (stagnation, oscillations, divergence) :

## Limites

- Une seule graine par essai : une petite différence peut venir du hasard.
- Les mini-lots ajoutent du bruit au gradient.
- Sigmoïdes avec erreur quadratique (choix de B) ; softmax et entropie
  croisée seraient une extension possible.
- Méthodes d'ordre deux (Newton) discutées dans le rapport, mais non testées :
  la hessienne ferait 2186 x 2186 entrées.

## Lien avec le rapport

Ma partie est dans `rapport/partie_C.tex`. Les sections de résultats sont à
compléter avec les CSV et les images de `resultats/experiences/`.
