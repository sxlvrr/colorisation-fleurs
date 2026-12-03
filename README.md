# Colorisation automatique d'images de fleurs

Projet ICO4108 Machine Learning (ESIEA). Un réseau U-Net, écrit en PyTorch, reçoit une
image en noir et blanc et prédit ses couleurs. Ce README tient lieu de rapport : la première
partie présente la démarche et les résultats, la seconde explique comment utiliser le code.

| Entrée | Colorisée par le modèle |
|---|---|
| ![](Exemples/fleur_noir_et_blanc.jpg) | ![](Exemples/fleur_noir_et_blanc_colorisee.png) |

**En bref.** Un U-Net entraîné avec la MSE colorise correctement les fleurs : il retrouve les
bonnes familles de couleurs, mais elles sont plus ternes et parfois décalées (le jaune vire à
l'orange, le lilas au rose). L'analyse montre que ce défaut vient de la fonction de coût, pas
d'un manque d'entraînement. Nous l'avons donc remplacée par la perte L1 : les couleurs
deviennent plus vives (chroma +6 %) et à peine plus justes (Δab −1,7 %), mais des taches de
couleur apparaissent là où le réseau hésite.

---

# Partie 1 : Rapport

## 1. Le problème

Coloriser une image, c'est retrouver les couleurs à partir de la seule luminosité. Le problème
est ambigu : une même fleur grise peut être jaune, rose ou blanche dans la réalité. Le réseau
doit s'appuyer sur la forme, la texture et le contexte (une feuille est presque toujours verte)
pour proposer une couleur plausible.

## 2. Représenter les couleurs : l'espace Lab

Une image est habituellement codée en **RGB** (rouge, vert, bleu). Mais dans ce codage, la
luminosité est mélangée aux trois canaux : le réseau devrait reconstruire l'image entière.

L'espace **Lab** sépare les deux informations :
- **L** est la luminosité, c'est-à-dire l'image en noir et blanc. C'est l'**entrée** du réseau.
- **a** (du vert au rouge) et **b** (du bleu au jaune) portent la couleur. C'est la **sortie** à prédire.

Le réseau n'a donc pas à reconstruire les détails de l'image, qu'il reçoit déjà : il se
concentre sur la couleur. L'image finale réunit le L d'origine et les a, b prédits.

Les valeurs sont ramenées à des plages simples avant l'entraînement : L / 100 donne [0, 1],
et a / 128, b / 128 donnent [-1, 1]. La conversion RGB <=> Lab est faite avec la bibliothèque
**Kornia**. L'aller-retour RGB -> Lab -> RGB redonne l'image de départ (erreur maximale 0,0000,
vérifiée par `python Code/Dataset.py`).

## 3. Les données

- **Dataset** : [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/),
   8189 photos de fleurs de 102 espèces.
- **Préparation** : chaque image est recadrée au centre puis réduite à 128 × 128 pixels, sans
  déformation.
- **Découpage** 6 551 images d'entraînement (80 %), 819 de validation (10 %),
  819 de test (10 %). Le test n'est jamais utilisé pendant l'entraînement.
- **Augmentation** : sur l'entraînement uniquement, une image sur deux est retournée en miroir.
  Une fleur retournée reste une fleur plausible, ce qui donne plus de variété au réseau.

## 4. Le modèle : un U-Net

Le U-Net a la forme d'un « U » :

    Entrée L (1 × 128 × 128)
      ↓ bloc descendant    32 canaux, 128 × 128  ──────────────┐
      ↓ bloc descendant    64 canaux,  64 × 64   ──────────┐   │
      ↓ bloc descendant   128 canaux,  32 × 32   ──────┐   │   │  connexions directes
      ↓ goulet            256 canaux,  16 × 16         │   │   │  (skip connections)
      ↑ bloc montant      128 canaux,  32 × 32   ◄─────┘   │   │
      ↑ bloc montant       64 canaux,  64 × 64   ◄─────────┘   │
      ↑ bloc montant       32 canaux, 128 × 128  ◄─────────────┘
    Sortie a, b (2 × 128 × 128), tanh

- **La partie descendante** réduit l'image (max-pooling) tout en augmentant le nombre de canaux :
  elle passe des détails locaux (contours, textures) à une vue d'ensemble (quel objet, où).
- **La partie montante** agrandit à nouveau (convolution transposée) pour revenir à 128 × 128.
- **Les connexions directes** recopient les informations fines de la descente vers la montée :
  sans elles, les couleurs déborderaient des contours.
- Chaque bloc enchaîne deux fois Convolution 3 × 3, BatchNorm et ReLU. La sortie passe par une
  **tanh**, qui donne des valeurs dans [-1, 1], comme a et b normalisés.

Le modèle compte 1,9 million de paramètres (`Code/Modele.py`).

## 5. Entraînement

- Optimiseur **AdamW**, taux d'apprentissage 10⁻³, weight decay 10⁻², lots de 32 images.
- **60 époques**, environ 30 minutes sur une carte AMD Radeon RX 7800 XT.
- À chaque époque, on mesure l'erreur sur la validation et on **garde le meilleur modèle**
  en validation, pas forcément le dernier.

## 6. Comment mesurer la qualité

La perte seule ne suffit pas : deux colorisations très différentes peuvent être aussi
plausibles l'une que l'autre. Nous mesurons donc deux grandeurs sur les 819 images de test,
en vraies unités Lab :

- **Δab** : la distance moyenne entre la couleur prédite et la vraie couleur, pixel par pixel,
  √((a − â)² + (b − b̂)²). Plus elle est basse, plus le modèle est fidèle.
- **Chroma** : l'intensité moyenne des couleurs prédites, √(â² + b̂²). Elle mesure si les couleurs
  sont vives ou ternes. Les vraies images sont à 31,4.

Comme point de comparaison, une image laissée grise (a = b = 0) obtient un Δab de 31,4 avec une
chroma de 0. Un modèle utile doit faire nettement mieux. Les chiffres seuls ne suffisant pas,
chaque expérience est aussi comparée en images, toujours sur les mêmes 6 images de test.

## 7. Résultats de la référence : U-Net + MSE

La première version utilise la **MSE** (erreur quadratique moyenne) comme fonction de coût.

| Modèle | Δab ↓ | Chroma |
|---|---|---|
| Image laissée grise | 31,40 | 0 |
| U-Net + MSE, 20 époques | 22,63 | 23,98 |
| U-Net + MSE, 60 époques | 20,09 | 24,43 |
| *Vraies images* | *0* | *31,40* |

**Courbes d'apprentissage (60 époques)**

![Courbes MSE](Resultats/baseline_60ep/courbes.png)

L'erreur d'entraînement baisse régulièrement. L'erreur de validation baisse jusqu'à l'époque 35
environ, puis se stabilise : le modèle commence à apprendre par cœur les images d'entraînement
(début de surapprentissage). Garder le meilleur modèle en validation évite d'en souffrir.

**Exemples sur le test** (Entrée, 20 époques, 60 époques, Originale)

![Comparaison 20 et 60 époques](Resultats/comparaison_20ep_60ep.png)

Ce qui marche :
- Les **feuillages** sont verts et les **fleurs** reçoivent la bonne famille de couleur.
- Les **contours** sont respectés : la couleur ne déborde presque pas, grâce aux connexions directes.

## 8. Limites

**Des couleurs ternes et décalées.** La chroma prédite (24,4) reste bien en dessous de la
réalité (31,4). Sur les images, les feuillages sont vert olive au lieu d'un vert franc, le jaune
vif du bouton d'or vire à l'orange, le lilas du bougainvillier vire au rose, et l'orange-rouge du
glaïeul vire au rose framboise.

**La cause : la MSE fait des moyennes.** Quand plusieurs couleurs sont possibles pour une même
forme, la MSE pousse le réseau à prédire leur moyenne, car c'est elle qui minimise l'erreur au
carré. Exemple : si une fleur est jaune (b = +60) dans la moitié des cas et bleue (b = −60) dans
l'autre, la prédiction qui minimise la MSE est b = 0 (c'est-à-dire du gris). Le réseau préfère
une couleur moyenne et terne à une couleur vive qui risquerait d'être fausse.

**Entraîner plus longtemps ne suffit pas.** Passer de 20 à 60 époques (trois fois plus long)
réduit le Δab de 11 %, mais la chroma ne gagne que 2 %. Le modèle devient plus précis, pas plus
coloré : le défaut vient bien de la fonction de coût, pas d'un manque d'entraînement.

**Le modèle ne connaît que les fleurs.** Sur une photo de chat, il colorie le pelage en violet,
comme un pétale, et l'arrière-plan en vert, comme un feuillage. Il ne sait colorier que ce qui
ressemble à ce qu'il a appris.

| Entrée | Colorisée | Originale |
|---|---|---|
| ![](Exemples/chat_noir_et_blanc.jpg) | ![](Exemples/chat_noir_et_blanc_colorisee.png) | ![](Exemples/chat_original.jpg) |

## 9. Amélioration : la perte L1

**L'idée.** La perte **L1** mesure l'écart sans le mettre au carré : |a − â| au lieu de (a − â)².
Ce changement modifie ce que le réseau cherche à prédire : avec la MSE, c'est la **moyenne** des
couleurs possibles ; avec la L1, c'est la **médiane**, c'est-à-dire la valeur du milieu.

Exemple : une fleur est jaune (b = +60) dans 70 % des cas et bleue (b = −60) dans 30 %.
- La MSE prédit la moyenne : 0,7 × 60 + 0,3 × (−60) = **+24**, un jaune délavé.
- La L1 prédit la médiane : **+60**, le jaune franc de la majorité.

La L1 devrait donc donner des couleurs plus vives, en choisissant la couleur la plus probable au
lieu de mélanger. C'est le seul changement : même modèle, mêmes données, mêmes réglages, même
graine, 60 époques (`python Code/train.py --perte l1`).

**Résultats sur le test**

| Modèle | Δab ↓ | Chroma |
|---|---|---|
| Image laissée grise | 31,40 | 0 |
| U-Net + MSE, 60 époques | 20,09 | 24,43 |
| **U-Net + L1, 60 époques** | **19,75** | **25,89** |
| *Vraies images* | *0* | *31,40* |

La chroma gagne 6 % : l'écart avec les vraies couleurs passe de 7,0 à 5,5, soit un cinquième du
retard rattrapé. C'est trois fois plus que le gain obtenu en entraînant trois fois plus longtemps
(section 8, +2 %). En revanche, le Δab ne baisse que de 1,7 %, alors que l'entraînement long le baissait de
11 %. Le gain sur la fidélité est donc faible.

**Vérification image par image.** Sur les 819 images de test, la L1 est meilleure sur 451 images
(55 %). L'écart moyen est de −0,34, avec un intervalle à 95 % de [−0,59 ; −0,08] : le gain est réel
sur ce jeu de test, mais petit. Ce calcul ne tient compte que des images, pas du hasard propre à
chaque entraînement.

**Courbes d'apprentissage (L1, 60 époques)**

![Courbes L1](Resultats/l1_60ep/courbes.png)

Même comportement qu'avec la MSE : la validation progresse de moins en moins et l'écart avec
l'entraînement se creuse. Le meilleur modèle est celui de l'époque 59. Le pic de l'époque 52
sur l'entraînement est une instabilité ponctuelle, aussitôt corrigée.

**Exemples sur le test** (Entrée, MSE, L1, Originale)

![Comparaison MSE et L1](Resultats/comparaison_mse_l1.png)

Ce qui s'améliore :
- Le **bouton d'or** (4ᵉ ligne) retrouve son jaune citron, alors que la MSE le rendait orange :
  c'est exactement l'effet attendu de la médiane.

Ce qui se dégrade :
- Le **pavot de Californie** (5ᵉ ligne) sort presque blanc avec une tache orange, alors que la MSE
  le rendait jaune.
- Le **bougainvillier** (2ᵉ ligne) mélange des zones lilas, roses et rouges dans la même fleur.

**Pourquoi ces taches ?** La L1 choisit une couleur au lieu de mélanger, mais quand le réseau
hésite, ce choix peut changer d'un pétale à l'autre. De plus, elle traite **a et b séparément** :
elle prend la médiane de a, puis celle de b, indépendamment. Si une fleur est jaune (b élevé)
dans certains cas et rose (a élevé) dans d'autres, les deux médianes peuvent tomber près de zéro,
et le résultat est une couleur pâle qui ne correspond à aucun des deux cas, comme le pavot.

## 10. Exploration : une palette de 64 couleurs

Cette partie prépare la piste « classification » de la section 11. Elle n'a pas servi à entraîner
le modèle final.

**L'idée.** Au lieu de prédire a et b comme des nombres continus, on choisit une couleur dans une
liste fixe, la **palette**. Pour la construire, on tire un million de couleurs (a, b) dans les
images d'entraînement, puis on les regroupe en 64 couleurs représentatives avec K-means, l'algorithme
vu dans le cours de clustering (cours 1).

![Palette](Resultats/palette/palette.png)

**Lire la figure.**
- **À gauche**, chaque cercle est une couleur de la palette, placée dans le plan (a, b). Sa taille
  indique sa fréquence. Les couleurs sont affichées à luminosité fixe, donc plus claires que dans
  les images.
- **À droite**, la fréquence de chaque couleur, de la plus courante à la plus rare.

**Ce que la figure montre :**
- **La palette couvre bien l'espace.** L'erreur de quantification moyenne est de 4,07 unités : un
  pixel est en moyenne à 4 unités de sa couleur de palette, alors qu'un Δab typique est de l'ordre
  de 20. La palette perd donc peu de précision.
- **Le gris domine.** Le plus gros cercle, au centre, représente 9 % des pixels, alors que la couleur
  la plus rare n'en représente que 0,3 %. Les 10 couleurs les plus fréquentes couvrent 42 % des
  pixels.

**Pourquoi c'est important.** Si le réseau doit choisir une couleur dans cette liste, le risque est
le même qu'avec la MSE : la réponse la plus sûre est terne, car le gris est le plus fréquent. Les
couleurs vives, rares, sont pénalisées. Pour corriger cela, il faudrait donner plus de poids aux
couleurs rares dans la fonction de coût. Cette version n'a pas été entraînée.

## 11. Conclusion

Nous avons construit une chaîne complète de colorisation : préparation des données en Lab,
U-Net, entraînement, mesures et colorisation de nouvelles images. Le U-Net entraîné avec la MSE
colorise les fleurs de façon crédible, mais avec des couleurs ternes.

L'analyse a montré que ce défaut vient de la fonction de coût : la MSE fait la moyenne des
couleurs possibles, et entraîner plus longtemps n'y change presque rien. Remplacer la MSE par la
L1 donne des couleurs plus vives et à peine plus justes, mesurées sur le test, mais crée des
taches quand le réseau hésite, parce qu'elle choisit a et b séparément.

**Pistes pour aller plus loin :**
- **Traiter la colorisation comme une classification** : choisir une couleur parmi une palette,
  en décidant a et b ensemble, et donner plus de poids aux couleurs rares. Cela répondrait aux
  deux défauts observés. La palette de 64 couleurs est déjà construite par K-means
  (`Code/palette.py`, `Resultats/palette/`, section 10).
- **Un encodeur pré-entraîné** (ResNet18), qui reconnaît déjà beaucoup d'objets et devrait
  mieux deviner de quelle fleur il s'agit.
- **Un dataset plus varié**, pour coloriser autre chose que des fleurs.

---

# Partie 2 : Utiliser le code

## Organisation

    Code/
      Dataset.py             images -> (L, ab), découpage train / validation / test (80 / 10 / 10)
      Modele.py              le U-Net, et le choix automatique GPU / processeur
      train.py               entraînement, sauvegarde du meilleur modèle en validation
      demo.py                métriques sur le jeu de test + figure de comparaison
      coloriser.py           colorise n'importe quelle image
      telecharger_fleurs.py  télécharge le dataset dans Flowers/
      comparer.py            compare deux modèles image par image sur le test
      palette.py             palette de 64 couleurs par K-means (section 10)
    Exemples/                images pour essayer, et leurs résultats
    Resultats/
      baseline_60ep/         U-Net + MSE, 60 époques (modèle de référence)
      baseline_20ep/         U-Net + MSE, 20 époques
      l1_60ep/               U-Net + L1, 60 époques
      comparaison_*.png      figures du rapport
      palette/               sortie de palette.py
    requirements.txt

## Installation

Prérequis : **Python 3.10 ou plus récent** et **Git**. Fonctionne sous Windows, Linux et macOS,
avec ou sans carte graphique : le code utilise automatiquement le GPU s'il en trouve un
(NVIDIA, AMD ou Apple), sinon le processeur. Chaque script affiche `Calcul sur : ...`.

**1. Récupérer le projet**

    git clone https://github.com/sxlvrr/colorisation-fleurs.git
    cd colorisation-fleurs

**2. Créer un environnement virtuel** (un dossier `.venv` qui contient les bibliothèques du projet)

| Windows | Linux / macOS |
|---|---|
| `python -m venv .venv` | `python3 -m venv .venv` |
| `.venv\Scripts\activate` | `source .venv/bin/activate` |

**3. Pour utiliser une carte graphique (facultatif)**, installer PyTorch *avant* l'étape 4 :

- **NVIDIA** (Windows, Linux) ou **AMD sous Linux** : la commande donnée sur [pytorch.org](https://pytorch.org/get-started/locally/).
- **AMD sous Windows** : la version ROCm d'AMD, avec Python 3.13. Exemple testé avec une
  Radeon RX 7800 XT (puce `gfx1101`), à adapter à la puce de la carte :

      pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1101]==2.15.0+rocm10.2.0"

- **Mac Apple Silicon** (M1 et suivants) : rien à faire, l'étape 4 suffit.

**4. Installer les dépendances**

    pip install -r requirements.txt

**5. Télécharger les images** (seulement pour entraîner ou évaluer, pas pour coloriser)

    python Code/telecharger_fleurs.py

Environ 330 Mo depuis le serveur d'Oxford, qui peut être lent.

## Vérifier l'installation

    python Code/Modele.py      # tailles en sortie de chaque bloc du U-Net
    python Code/Dataset.py     # découpage, tailles des tenseurs, aller-retour RGB -> Lab -> RGB (dataset requis)

## Tester un modèle déjà entraîné

Les modèles entraînés sont fournis dans `Resultats/`. Rien à entraîner.

**Coloriser ses propres images** (couleur ou noir et blanc, de n'importe quelle taille) :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/l1_60ep/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`.
Par défaut, le modèle utilisé est `Resultats/baseline_60ep/unet.pth`.

**Évaluer sur le jeu de test** (819 images jamais vues pendant l'entraînement, dataset requis) :

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

Pour comparer deux modèles image par image (combien d'images sont meilleures, avec quel écart) :

    python Code/comparer.py Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

Le script affiche Δab et chroma de chaque modèle. Avec un modèle, il enregistre
`comparaison.png` à côté des poids ; avec plusieurs, `Resultats/comparaison_modeles.png`.

## Lancer un entraînement (dataset requis)

    python Code/train.py --epochs 2 --limite 200                     # essai rapide, dans Resultats/essai
    python Code/train.py --sortie Resultats/mon_essai                # U-Net + MSE, 60 époques
    python Code/train.py --perte l1 --sortie Resultats/mon_essai_l1  # U-Net + L1, 60 époques

Options : `--epochs` (60), `--batch` (32), `--lr` (1e-3), `--perte` (`mse` ou `l1`),
`--limite` (nombre d'images), `--sortie`. Le dossier de sortie reçoit le meilleur modèle en
validation (`unet.pth`) et les courbes de perte (`courbes.png`).