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
      Dataset.py     images -> (L, ab), découpage train / validation / test (80 / 10 / 10)
      Modele.py      le U-Net
      train.py       entraînement, sauvegarde du meilleur modèle en validation
      demo.py        métriques sur le jeu de test + figure de comparaison
      coloriser.py   colorise n'importe quelle image
      palette.py     optionnel : palette de 64 couleurs par K-means
    Exemples/        une image noir et blanc pour essayer, et son résultat
    Resultats/
      baseline_60ep/     modèle de référence : unet.pth, courbes.png, comparaison.png
      baseline_20ep/     même modèle, entraîné 20 époques
      palette/           sortie de palette.py
    requirements.txt

## Données

[Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) : 8 189 photos de fleurs.
Les étiquettes de classe ne sont pas utilisées. Pour installer les images (PowerShell, depuis ce dossier) :

    curl.exe -L -o 102flowers.tgz https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
    tar -xzf 102flowers.tgz
    Rename-Item jpg Flowers

Le dossier `Flowers/` doit alors contenir `image_00001.jpg` à `image_08189.jpg`.

## Installation

Le projet tourne sur GPU. Il a été testé sous Windows 11 avec une AMD Radeon RX 7800 XT
(`gfx1101`), le pilote Adrenalin 26.11.2 et Python 3.13.

    py -3.13 -m venv .venv-gpu
    .venv-gpu\Scripts\Activate.ps1
    python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1101]==2.15.0+rocm10.2.0" "torchvision[device-gfx1101]==0.29.2+rocm10.2.0"
    pip install -r requirements.txt

- Pour une autre carte AMD, remplacer `gfx1101` par la puce de la carte.
- Pour une carte NVIDIA, installer PyTorch avec la commande donnée sur [pytorch.org](https://pytorch.org/get-started/locally/).

Dans PyTorch, le GPU AMD s'appelle aussi `cuda`. Les avertissements `MIOpen` affichés au
démarrage n'empêchent pas l'entraînement. Sans GPU, les scripts s'arrêtent avec un message.

## Vérifier l'installation

    python Code/Dataset.py     # découpage, tailles des tenseurs, aller-retour RGB -> Lab -> RGB
    python Code/Modele.py      # tailles en sortie de chaque bloc du U-Net

## Lancer un entraînement

    python Code/train.py --sortie Resultats/mon_essai   # 60 époques, environ 30 min
    python Code/train.py --epochs 2 --limite 200        # essai rapide, dans Resultats/essai

Options : `--epochs` (60), `--batch` (32), `--lr` (1e-3), `--limite` (nombre d'images), `--sortie`.
Le dossier de sortie reçoit le meilleur modèle en validation (`unet.pth`) et les courbes de perte (`courbes.png`).

## Tester un modèle déjà entraîné

Le modèle de référence est fourni : `Resultats/baseline_60ep/unet.pth`.

**Coloriser ses propres images** (couleur ou noir et blanc, de n'importe quelle taille) :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/mon_essai/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`.

**Évaluer sur le jeu de test** (819 images jamais vues pendant l'entraînement) :

    python Code/demo.py
    python Code/demo.py --poids Resultats/mon_essai/unet.pth

Le script affiche le Δab moyen et la chroma moyenne, et enregistre `comparaison.png` à côté des poids.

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
