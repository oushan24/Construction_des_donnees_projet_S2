# Annotation automatique et évaluation — *L'Île des Pingouins*

> Projet universitaire d'annotation linguistique sur un extrait d'*L'Île des Pingouins* d'Anatole France, avec évaluation des outils NLP automatiques.

**Auteurs :** Anna Sugak · Anna Ushmarina · Serafima Klimova  
**Corpus :** Extrait de *L'Île des Pingouins*, Anatole France (via [Project Gutenberg](https://www.gutenberg.org/))  
**Phénomènes étudiés :** Épithètes · Entités Nommées (NER)

---

## Table des matières

1. [Présentation du corpus et des phénomènes](#1-présentation-du-corpus-et-des-phénomènes)
2. [Annotation manuelle — Épithètes](#2-annotation-manuelle--épithètes)
3. [Annotation manuelle — Entités Nommées](#3-annotation-manuelle--entités-nommées-ner)
4. [Outils d'annotation automatique](#4-outils-dannotation-automatique)
5. [Méthodologie d'évaluation](#5-méthodologie-dévaluation)
6. [Résultats et analyse](#6-résultats-et-analyse)
7. [Conclusion](#7-conclusion)

---

## 1. Présentation du corpus et des phénomènes

Le corpus se compose de deux chapitres de *L'Île des Pingouins*, roman satirique stylisé à la manière d'un traité théologique, ce qui lui confère une richesse stylistique particulière.

Deux phénomènes linguistiques ont été retenus :

- **Épithètes** — jouent un rôle sémantique fondamental dans la caractérisation religieuse et morale des personnages et objets du récit.
- **Entités Nommées (NER)** — personnages, lieux et créatures mythologiques, très présents dans ce texte.

---

## 2. Annotation manuelle — Épithètes

L'annotation a été réalisée sur la plateforme **INCEpTION**, avec une approche sémantique et pragmatique (*fine-grained*) plutôt que purement syntaxique.

| Catégorie | Description | Occurrences |
|---|---|---|
| `Descriptive` | Caractéristiques physiques, objectives et mesurables | 62 |
| `Formulaire` | Titres figés, formules religieuses, épithètes dogmatiques | 43 |
| `Évaluative` | Jugements de valeur moraux, esthétiques ou intellectuels | 28 |
| `Affective` | Expressions de sentiments forts ou de souffrance | 4 |
| **Total** | | **137** |

Cette granularité vise à observer la réaction d'un outil automatique face à des nuances discursives.

---

## 3. Annotation manuelle — Entités Nommées (NER)

Trois catégories ont été définies pour refléter la spécificité du texte :

| Catégorie | Description | Occurrences |
|---|---|---|
| `PER` (Personnage) | Figures humaines, religieuses ou historiques | 174 |
| `CRE` (Créature) | Êtres mythologiques et animaux à statut narratif particulier | 94 |
| `LOC` (Lieu) | Espaces géographiques, symboliques et religieux | 41 |
| **Total** | | **309** |

---

## 4. Outils d'annotation automatique

### 4.1 Épithètes — spaCy

Modèle utilisé : `fr_dep_news_trf` (architecture Transformer pour le français).

La détection repose sur l'analyseur de dépendances : un token est étiqueté `EPITHETE` s'il est adjectif (`POS = ADJ`) lié par la relation `amod` à un nom, nom propre ou pronom. Les attributs du sujet (ex. *il était embarrassé*) sont correctement exclus.

> L'outil attribue un tag unique `EPITHETE`, sans distinction des sous-catégories sémantiques — la syntaxe seule ne permet pas de discriminer ces nuances de manière fiable.

### 4.2 NER — GLiNER

Modèle utilisé : [`gliner_multi-v2.1`](https://github.com/urchade/GLiNER) (multilingue, zero-shot).

GLiNER a été préféré à spaCy NER pour deux raisons :

- **Adaptabilité** — supporte des catégories non standard comme `CRE` via le langage naturel, sans fine-tuning.
- **Précision linguistique** — les étiquettes sont formulées directement en français, optimisant la détection native.

Seuil de confiance fixé à **0.5** (choix délibéré pour maximiser le rappel).

---

## 5. Méthodologie d'évaluation

Le script d'évaluation est développé en **Python** avec `scikit-learn`. L'alignement entre annotation manuelle (Gold Standard) et automatique repose sur les **offsets de caractères** plutôt que sur les tokens, pour contourner les divergences de tokenisation (apostrophes, traits d'union).

```python
y_true = []
y_pred = []

for start_m, end_m, tag_m in annotations_manuelles:
    y_true.append(tag_m)
    tag_a = 'O'
    for (start_a, end_a, t_a) in annotations_automatiques:
        if max(start_m, start_a) < min(end_m, end_a):
            tag_a = t_a
            break
    y_pred.append(tag_a)
```

---

## 6. Résultats et analyse

### 6.1 Épithètes

**Détection binaire (toutes catégories confondues)**

| Métrique | Valeur |
|---|---|
| Précision | 0.43 |
| Rappel | **0.90** |
| F1-score | 0.59 |

Le rappel excellent (90 %) montre que l'outil identifie la quasi-totalité des épithètes. La précision faible (43 %) s'explique par un phénomène d'**hypercorrection** : l'outil annote des adjectifs attributs qui ne sont pas des épithètes syntaxiques.

**Détection par sous-catégorie**

| Catégorie manuelle | Trouvées par l'outil |
|---|---|
| Descriptive (62) | 58 |
| Formulaire (43) | 37 |
| Évaluative (28) | 24 |
| Affective (4) | 4 |

L'outil est insensible à la sémantique : il retrouve aussi bien les épithètes physiques que les titres figés, mais **ne peut pas restituer la richesse pragmatique** du texte.

---

### 6.2 Entités Nommées

**Performances globales**

| Catégorie | Précision | Rappel | F1-score | Support |
|---|---|---|---|---|
| `PER` | 0.56 | 0.75 | **0.64** | 174 |
| `LOC` | 0.40 | 0.56 | 0.47 | 41 |
| `CRE` | 0.39 | 0.50 | 0.44 | 94 |
| **Global (weighted)** | **0.49** | **0.65** | **0.56** | 309 |

**Points clés :**

- `PER` est la catégorie la mieux reconnue (F1 = 0.64), grâce aux majuscules des noms propres — mais l'outil sur-annote les titres honorifiques.
- `LOC` souffre de la nature abstraite et mythologique des lieux (*le Paradis*, *l'enfer*), peu représentés dans les corpus d'entraînement classiques.
- `CRE` est la plus difficile (F1 = 0.44) : la catégorie est très spécifique au corpus et l'outil peine à distinguer un nom commun (*centaure*) d'une entité nommée.
- La **matrice de confusion** révèle que les erreurs proviennent principalement de faux positifs et faux négatifs, non de confusion entre classes — signe que la frontière humain/animal propre au texte d'Anatole France perturbe aussi la machine.

---

## 7. Conclusion

Ce projet met en évidence l'écart entre la complexité sémantique d'un texte littéraire/religieux et les capacités des outils NLP automatiques :

- L'automatisation garantit un **excellent rappel** et un gain de temps considérable pour le repérage de base.
- L'**annotation manuelle guidée** reste indispensable pour toute analyse qualitative fine.
- La création du script d'évaluation a souligné l'importance cruciale de la **standardisation de la tokenisation** dans les pipelines NLP.

---

## Répartition des rôles

| Membre | Contributions |
|---|---|
| **Serafima Klimova** | Annotation manuelle des épithètes · Développement du script `compare.py` · Rédaction du compte rendu · Rédaction du README |
| **Anna Ushmarina** | Développement des scripts pour génération des annotations automatiques `epithetes.py` et `ner.py`· Rédaction du compte rendu · Création du dépôt Git |
| **Anna Sugak** | Le choix du corpus · Annotation manuelle NER · Rédaction du compte rendu |

---

## Structure du dépôt

```
.
├── corpus/               # Texte source (extrait Project Gutenberg)
├── annotation/           # Fichiers d'annotation INCEpTION (WebAnno TSV 3.3)
├── scripts/
│   ├── epithetes_spacy.py    # Annotation automatique des épithètes
│   ├── ner_gliner.py         # Annotation automatique NER
│   └── evaluation.py         # Script d'évaluation (alignement par offsets)
└── README.md
```

## Dépendances

```bash
pip install spacy scikit-learn gliner
python -m spacy download fr_dep_news_trf
```