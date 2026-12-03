# Colorisation automatique d'images de fleurs

Projet ICO4108 Machine Learning (ESIEA). Un réseau U-Net, écrit en PyTorch, reçoit une
image en noir et blanc et prédit ses couleurs.

| Entrée | Colorisée par le modèle |
|---|---|
| ![](Exemples/fleur_noir_et_blanc.jpg) | ![](Exemples/fleur_noir_et_blanc_colorisee.png) |

## Principe

L'image est passée dans l'espace de couleurs **Lab** (conversion faite avec Kornia) :
- **L** est la luminosité, c'est-à-dire l'image en noir et blanc. C'est l'entrée du réseau.
- **a** et **b** sont les deux composantes de couleur. Ce sont elles que le réseau doit prédire.

L'image colorisée est reconstruite en réunissant le L d'origine et les a, b prédits.

## Organisation

    Code/
      Dataset.py             images -> (L, ab), découpage train / validation / test (80 / 10 / 10)
      Modele.py              le U-Net, et le choix automatique GPU / processeur
      train.py               entraînement, sauvegarde du meilleur modèle en validation
      demo.py                métriques sur le jeu de test + figure de comparaison
      coloriser.py           colorise n'importe quelle image
      telecharger_fleurs.py  télécharge le dataset dans Flowers/
      palette.py             optionnel : palette de 64 couleurs par K-means
    Exemples/                une image noir et blanc pour essayer, et son résultat
    Resultats/
      baseline_60ep/         modèle de référence : unet.pth, courbes.png, comparaison.png
      baseline_20ep/         même modèle, entraîné 20 époques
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

Le dataset est [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) :
8 189 photos de fleurs, environ 330 Mo. Les étiquettes de classe ne sont pas utilisées.

## Vérifier l'installation

    python Code/Modele.py      # tailles en sortie de chaque bloc du U-Net
    python Code/Dataset.py     # découpage, tailles des tenseurs, aller-retour RGB -> Lab -> RGB (dataset requis)

## Tester le modèle déjà entraîné

Le modèle de référence est fourni : `Resultats/baseline_60ep/unet.pth`. Rien à entraîner.

**Coloriser ses propres images** (couleur ou noir et blanc, de n'importe quelle taille) :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/mon_essai/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`.
Le modèle a appris sur des fleurs : sur d'autres sujets, les couleurs seront peu crédibles.

**Évaluer sur le jeu de test** (819 images jamais vues pendant l'entraînement, dataset requis) :

    python Code/demo.py
    python Code/demo.py --poids Resultats/mon_essai/unet.pth

Le script affiche le Δab moyen et la chroma moyenne, et enregistre `comparaison.png` à côté des poids.

## Lancer un entraînement (dataset requis)

    python Code/train.py --epochs 2 --limite 200        # essai rapide, dans Resultats/essai
    python Code/train.py --sortie Resultats/mon_essai   # entraînement complet, 60 époques

Options : `--epochs` (60), `--batch` (32), `--lr` (1e-3), `--limite` (nombre d'images), `--sortie`.
Le dossier de sortie reçoit le meilleur modèle en validation (`unet.pth`) et les courbes de perte (`courbes.png`).

Durée de l'entraînement complet : environ 30 min sur une Radeon RX 7800 XT. Sur processeur,
environ 7 min par époque sur notre machine, soit environ 7 h pour 60 époques : l'essai rapide
(environ 30 s) suffit pour vérifier que tout marche.

## Résultats sur le jeu de test

Δab : écart moyen de couleur avec l'image originale (plus bas = mieux).
Chroma : intensité moyenne des couleurs. Les vraies images sont à 31,4.

| Modèle | Δab | Chroma |
|---|---|---|
| Image laissée grise (a = b = 0) | 31,40 | 0 |
| U-Net + MSE, 20 époques | 22,63 | 23,98 |
| U-Net + MSE, 60 époques | 20,09 | 24,43 |

Les couleurs prédites sont plus ternes que les vraies, à cause de la perte MSE : quand
plusieurs couleurs sont possibles, elle fait leur moyenne.

## Environnement testé

- Windows 11, AMD Radeon RX 7800 XT (ROCm), Python 3.13 : tous les scripts.
- Windows 11, processeur seul (installation neuve, PyTorch CPU), Python 3.13 : tous les scripts.
- Versions : torch 2.15, kornia 0.9.2, numpy 2.5, scikit-learn 1.9, matplotlib 3.11, pillow 12.3.
