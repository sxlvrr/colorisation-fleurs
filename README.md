# Colorisation de fleurs avec un U-Net

Projet ICO4108 Machine Learning (ESIEA). L'idée : donner à un réseau de neurones une photo de
fleur en noir et blanc, et lui demander de deviner les couleurs. Une petite application permet
d'essayer le modèle sur ses propres photos, sans rien coder.

| Entrée (noir et blanc) | Colorisée par le modèle final |
|---|---|
| ![](Exemples/fleur_noir_et_blanc.jpg) | ![](Exemples/fleur_noir_et_blanc_colorisee.png) |

## Ce qu'on a fait

Notre premier modèle marche, mais il colorie trop terne. On a cherché pourquoi, puis essayé deux idées :
- changer la fonction d'erreur, pour que le modèle ose des couleurs vives (la **perte L1**) ;
- modifier un peu les images d'entraînement, pour qu'il arrête d'apprendre par cœur (l'**augmentation de données**).

Chacune aide un peu, et ensemble elles donnent le meilleur résultat. C'est notre modèle final.

## Comment ça marche

Une image couleur se décompose en luminosité et en couleur (espace Lab). Le réseau reçoit la
luminosité, c'est-à-dire l'image en noir et blanc, et prédit la couleur. On recolle ensuite les deux.

**Les données.** 8 189 photos de fleurs ([Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)),
redimensionnées en 128 × 128. On les répartit en trois lots : pour apprendre (80 %), pour choisir le
meilleur modèle (10 %) et pour le score final (10 %). Le dernier lot n'est regardé qu'une fois, à la fin,
comme un examen dont on ne voit le sujet que le jour J.

**Le réseau.** C'est un U-Net : il résume l'image pour comprendre la scène (quel objet, où), puis la
reconstruit en couleur. Des liaisons directes gardent les contours nets. On l'entraîne sur 60 passages
complets des données, et on garde la version qui se débrouille le mieux sur le lot de validation.

**Mesurer.** Deux chiffres suffisent :
- l'**erreur de couleur** : l'écart moyen entre la couleur prédite et la vraie. Plus c'est bas, mieux c'est ;
- la **vivacité** : l'intensité moyenne des couleurs. Les vraies photos sont vives ; un modèle terne l'est peu.

## Ce qu'on a testé

Tous les essais utilisent le même réseau et les mêmes réglages, sauf ce qu'on change. Les chiffres
viennent du lot de validation.

| Essai | Erreur de couleur ↓ | Vivacité | Verdict |
|---|---|---|---|
| Référence (fonction MSE) | 20,16 | 24,64 | couleurs ternes |
| Perte L1 | 19,90 | 26,12 | plus vive, avec quelques taches |
| Augmentation forte | 23,47 | 23,41 | trop forte, le modèle se dégrade |
| Augmentation douce | 19,82 | 24,45 | moins d'apprentissage par cœur |
| **L1 + augmentation douce** | **19,51** | **25,42** | **modèle final** |

Quelques leçons :
- **Entraîner plus longtemps ne règle pas la couleur.** Le problème vient de la fonction d'erreur :
  la MSE fait la moyenne des couleurs possibles, et une moyenne est terne.
- **Le surapprentissage** se voit quand l'erreur sur les images d'entraînement est bien meilleure que
  sur les images de validation. La référence en souffre. L'augmentation douce le réduit, la forte est trop dure.
- **On ne change jamais les couleurs** pendant l'augmentation, sinon le modèle apprend de fausses réponses.
  On se limite donc au miroir, à un zoom aléatoire et, pour la version forte, à un peu de bruit sur la luminosité.
- **La perte L1** choisit la couleur la plus probable au lieu de mélanger. Le résultat est plus vif, mais
  parfois une tache pâle apparaît quand le modèle hésite, comme sur le pavot.

## Le score final

Le modèle final a été choisi sur le lot de validation. Une seule fois, on l'a mesuré sur le lot de test,
à côté de la référence :

| Modèle (test) | Erreur de couleur ↓ | Vivacité |
|---|---|---|
| Image laissée grise | 31,40 | 0 |
| Référence | 20,09 | 24,43 |
| **Modèle final** | **19,20** | **25,32** |

Le gain est réel, mais modeste. Le modèle final fait mieux que la référence sur environ six images sur dix,
et ses couleurs restent un peu plus ternes que la réalité.

**Limites.** Le modèle ne connaît que les fleurs : sur la photo d'un chat, le museau devient rose-violet.
Et chaque modèle n'a été entraîné qu'une fois. Un autre tirage au hasard donnerait des chiffres un peu différents.

## Bonus : une palette de 64 couleurs

Cette partie ne sert pas à l'entraînement. On a regroupé les couleurs des photos en 64 teintes
représentatives, avec K-means (vu en cours).

![Palette](Resultats/palette/palette.png)

Le gris domine très largement, car c'est la couleur la plus fréquente. Un modèle qui choisirait ses
couleurs dans cette palette aurait donc tendance à mettre du gris. C'est une piste pour la suite.

## L'application

`Code/application.py` ouvre une fenêtre : on choisit une photo et un modèle, puis on enregistre le
résultat. Elle affiche côte à côte l'original, ce que voit le modèle (le noir et blanc) et la version
colorisée. Elle utilise Tkinter, livré avec Python, donc elle marche sous Windows, macOS et Linux.

![Application](Exemples/application.png)

---

# Utiliser le code

## Organisation

    Code/
      application.py         l'application graphique
      coloriser.py           colorisation en ligne de commande
      Dataset.py             images -> (L, ab), augmentation, découpage
      Modele.py              le U-Net et son chargement
      train.py               entraînement
      demo.py                mesures (validation ou test)
      comparer.py            comparaison de deux modèles image par image
      palette.py             palette de 64 couleurs (bonus)
      telecharger_fleurs.py  téléchargement du dataset
    Exemples/                images d'exemple et capture de l'application
    Resultats/               un dossier par modèle : unet.pth, courbes.png, journal.txt
    requirements.txt

## Installation

Prérequis : **Python 3.12 ou plus récent** et **Git**. Le code utilise la carte graphique si elle est
compatible (NVIDIA, AMD ou Apple), sinon le processeur.

1. Décompresser l'archive, puis ouvrir un terminal dans le dossier `colorisation-fleurs`
   (celui qui contient ce README). Le projet est aussi sur GitHub :

       git clone https://github.com/sxlvrr/colorisation-fleurs.git
       cd colorisation-fleurs

2. Créer un environnement virtuel :

   | Windows | Linux / macOS |
   |---|---|
   | `python -m venv .venv` | `python3 -m venv .venv` |
   | `.venv\Scripts\activate` | `source .venv/bin/activate` |

3. Carte graphique (facultatif) : installer PyTorch avant l'étape 4, avec la commande de
   [pytorch.org](https://pytorch.org/get-started/locally/). Pour une carte AMD sous Windows, la version
   ROCm d'AMD a été testée avec une Radeon RX 7800 XT et Python 3.13 :

       pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1101]==2.15.0+rocm10.2.0"

   Sur Mac Apple Silicon, cette étape n'est pas nécessaire.

4. Installer les dépendances :

       pip install -r requirements.txt

5. Pour l'application, Tkinter doit être présent. Il l'est déjà sous Windows et avec l'installeur de
   python.org sur macOS. Sinon :

   | Système | Commande |
   |---|---|
   | Ubuntu, Debian | `sudo apt install python3-tk` |
   | Fedora | `sudo dnf install python3-tkinter` |
   | macOS avec Homebrew | `brew install python-tk` |

6. Seulement pour entraîner ou mesurer (pas pour colorier) : télécharger les images, environ 330 Mo.

       python Code/telecharger_fleurs.py

## Colorier des images

Les modèles entraînés sont déjà dans `Resultats/`. Le plus simple est l'application :

    python Code/application.py

En ligne de commande :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/baseline_60ep/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`. Le modèle par défaut
est le modèle final.

## Mesurer les modèles (dataset requis)

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth
    python Code/comparer.py Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

Les deux scripts mesurent sur le lot de **validation** par défaut. Ajouter `--jeu test` pour le score final.

## Entraîner (dataset requis)

    python Code/train.py --epochs 2 --limite 200      # essai rapide, dans Resultats/essai
    python Code/train.py --sortie Resultats/mon_essai # réglages du modèle final

Pour refaire les modèles fournis (environ 30 minutes chacun sur un bon GPU) :

    python Code/train.py --epochs 20 --sortie Resultats/baseline_20ep --augmentation miroir --perte mse
    python Code/train.py --sortie Resultats/baseline_60ep --augmentation miroir --perte mse
    python Code/train.py --sortie Resultats/l1_60ep --augmentation miroir --perte l1
    python Code/train.py --sortie Resultats/forte_60ep --augmentation forte --perte mse
    python Code/train.py --sortie Resultats/douce_60ep --augmentation douce --perte mse
    python Code/train.py --sortie Resultats/l1_douce_60ep --augmentation douce --perte l1

Options, avec la valeur par défaut entre parenthèses :
- `--epochs` (60), `--batch` (32), `--lr` (1e-3) ;
- `--perte` : `mse` ou `l1` (l1) ;
- `--augmentation` : `miroir`, `douce` ou `forte` (douce) ;
- `--graine` (0) : change le tirage au hasard ;
- `--limite` : nombre d'images, pour un essai rapide ;
- `--sortie` : dossier qui reçoit le meilleur modèle (`unet.pth`) et les courbes (`courbes.png`).
