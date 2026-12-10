# Colorisation automatique de fleurs

Projet ICO4108 Machine Learning (ESIEA). Un réseau de neurones reçoit une photo en noir et
blanc et devine ses couleurs. Une application permet de colorier ses propres images, sans
écrire de code.

| Entrée (noir et blanc) | Colorisée par le modèle final |
|---|---|
| ![](Exemples/fleur_noir_et_blanc.jpg) | ![](Exemples/fleur_noir_et_blanc_colorisee.png) |

## En bref

- Un **U-Net** (un type de réseau de neurones pour les images) apprend à colorier à partir de
  6 551 photos de fleurs.
- La première version donne des couleurs **ternes**. La cause : la fonction de coût utilisée
  (la MSE) calcule une moyenne des couleurs possibles, et une moyenne tend vers le gris.
- Deux améliorations, testées séparément puis ensemble :
  - la **perte L1**, qui choisit la couleur la plus probable au lieu de la moyenne : les couleurs
    sont plus vives ;
  - une **augmentation douce des données**, qui réduit le **surapprentissage** (le réseau
    apprend ses images par cœur au lieu d'apprendre des règles).
- Le **modèle final** (L1 + augmentation douce) est le meilleur sur le jeu de test, qui n'a
  jamais servi à le choisir : il fait mieux que la référence sur 62 % des images.

## Le principe

**Lab au lieu de RGB.** Une image est en général codée en RGB. On la convertit en Lab, où
L est la luminosité et a, b portent la couleur. Le réseau reçoit L (l'image en noir et blanc)
et prédit a et b. L'image finale réunit le L d'origine et les a, b prédits.

**Les données.** 8 189 photos de fleurs ([Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)),
réduites à 128 × 128 pixels. Elles sont réparties en trois parties :
- **entraînement** (80 %) : le réseau apprend ;
- **validation** (10 %) : on choisit le meilleur modèle ;
- **test** (10 %) : utilisé une seule fois, à la fin, pour donner le score final. C'est comme
  un examen dont on ne regarde pas le sujet avant le jour J.

**Le réseau.** Le U-Net réduit d'abord l'image pour comprendre la scène (quel objet, où), puis
l'agrandit à nouveau. Des liaisons directes recopient les détails fins de la première moitié vers
la seconde, pour garder des contours nets. Il a 1,9 million de paramètres.

**L'entraînement.** On utilise AdamW pendant 60 époques (une époque = un passage sur toutes les
images), soit environ 30 minutes sur une carte graphique AMD. À chaque époque, on garde le meilleur
modèle sur la validation.

**Mesurer la qualité.** Deux chiffres :
- **l'erreur de couleur (Δab)** : l'écart moyen entre la couleur prédite et la vraie couleur,
  pixel par pixel. Plus elle est basse, mieux c'est ;
- **la vivacité (chroma)** : l'intensité moyenne des couleurs. Les vraies images ont une
  vivacité de 31,5 ; un modèle terne reste en dessous.

Une image laissée grise a une erreur de 31,5. C'est le point de départ à battre.

Pour savoir si un écart entre deux modèles est réel, on compare leurs résultats image par image.
Si l'**intervalle de confiance à 95 %** de l'écart ne contient pas 0, l'écart est très probablement
réel et non dû au hasard des images.

## Les expériences

Toutes utilisent le même réseau, les mêmes données et 60 époques, sauf mention contraire.
Les chiffres sont mesurés sur la validation.

| Expérience | Erreur de couleur (Δab) ↓ | Vivacité (chroma) | Ce qu'on en retient |
|---|---|---|---|
| Image laissée grise | 31,47 | 0 | point de départ |
| MSE, 20 époques | 22,59 | 24,06 | |
| **MSE, 60 époques (référence)** | **20,16** | **24,64** | couleurs ternes |
| Perte L1 | 19,90 | 26,12 | couleurs plus vives, quelques taches |
| Augmentation forte | 23,47 | 23,41 | trop forte : le modèle se dégrade |
| Augmentation douce | 19,82 | 24,45 | moins de surapprentissage |
| **L1 + augmentation douce** | **19,51** | **25,42** | **modèle final** |

**Plus d'époques ne suffit pas.** Avec 3 fois plus d'époques, l'erreur baisse un peu, mais la
vivacité ne gagne presque rien. Le défaut vient de la fonction de coût, pas du manque
d'entraînement.

**Le surapprentissage.** Dans la référence, l'erreur sur la validation est presque le double de
celle sur l'entraînement (0,0217 contre 0,0121) : le réseau apprend par cœur. Pour réduire cela,
on utilise l'augmentation des données : à chaque passage, les images sont légèrement modifiées.
Une règle s'impose : ne jamais changer les couleurs, car la couleur est justement la bonne réponse.
On utilise donc :
- le **miroir** (une image sur deux est retournée) ;
- un **zoom** : on découpe au hasard un carré plus petit de l'image, puis on le ramène à 128 × 128 ;
- un **léger bruit** sur la luminosité, dans la version forte seulement.

L'augmentation **forte** (zoom de 60 à 100 %, avec bruit) réduit bien l'écart, mais le modèle
devient nettement moins bon. L'augmentation **douce** (zoom de 80 à 100 %, sans bruit) est le
bon dosage : l'écart disparaît presque, et l'erreur baisse un peu.

**La perte L1.** La MSE calcule une moyenne, la L1 calcule une médiane (la valeur du milieu).
Si une fleur est jaune dans 70 % des cas et bleue dans 30 %, la moyenne donne un jaune délavé,
alors que la médiane donne le jaune franc. La L1 rend donc les couleurs plus vives. Son défaut :
elle traite a et b séparément, ce qui laisse parfois des taches pâles quand le réseau hésite
(le pavot, par exemple).

**La combinaison.** Les deux idées agissent sur des choses différentes, et leurs gains
s'additionnent : c'est le modèle final. Il est meilleur que la référence, la L1 seule et
l'augmentation douce seule, avec un intervalle de confiance qui ne contient pas 0.

## Résultat final, sur le test

Le modèle final a été choisi sur la validation. Le test n'a été mesuré qu'une fois, pour lui et
pour les deux modèles de référence.

| Modèle (test, 819 images) | Erreur de couleur (Δab) ↓ | Vivacité (chroma) |
|---|---|---|
| Image laissée grise | 31,40 | 0 |
| Référence (MSE) | 20,09 | 24,43 |
| **Modèle final (L1 + augmentation douce)** | **19,20** | **25,32** |

Le modèle final fait mieux que la référence sur 508 images sur 819 (62 %). L'écart moyen est de
−0,90, avec un intervalle de confiance à 95 % de [−1,18 ; −0,61] : le gain est réel, mais modeste.
Les couleurs restent un peu plus ternes que les vraies (25 contre 31).

**Limites.**
- Le modèle ne connaît que les fleurs. Sur la photo d'un chat, le museau devient rose-violet.
- Chaque modèle n'a été entraîné qu'une seule fois. Un autre tirage au hasard donnerait des
  chiffres un peu différents (option `--graine`).

## Bonus : une palette de 64 couleurs

Cette partie n'a pas servi à entraîner le modèle. On a rassemblé un million de couleurs des images
d'entraînement, puis on les a regroupées en 64 couleurs représentatives avec K-means (l'algorithme
de regroupement vu en cours).

![Palette](Resultats/palette/palette.png)

- À gauche, chaque cercle est une couleur de la palette, placée selon a et b. Plus il est gros,
  plus elle est fréquente.
- Le **gris domine** : la couleur la plus fréquente couvre 9 % des pixels, et les 10 plus
  fréquentes couvrent 42 %.
- La palette est assez précise : un pixel est en moyenne à 4 unités de sa couleur de palette,
  alors qu'une erreur typique du modèle est de 20.

Conséquence : si le réseau devait choisir une couleur dans cette liste, il choisirait le plus
souvent du gris, car c'est le plus fréquent. C'est une piste pour la suite.

## L'application

`Code/application.py` ouvre une fenêtre pour colorier une image sans écrire de code :
1. **Ouvrir une image...** : choisir une photo (couleur ou noir et blanc, n'importe quelle taille) ;
2. **Modèle** : choisir un des modèles entraînés ; l'image est recolorisée aussitôt, ce qui permet
   de comparer les expériences ;
3. **Enregistrer...** : sauvegarder l'image colorisée.

La fenêtre affiche côte à côte l'originale, ce que reçoit le modèle (le noir et blanc), et le
résultat.

![Application](Exemples/application.png)

Quelques choix :
- **Tkinter**, l'outil d'interface fourni avec Python. Rien à installer en plus, et le même code
  marche sous Windows, macOS et Linux.
- **L'image n'est pas déformée.** Le modèle travaille sur une version dont le petit côté fait
  128 pixels, puis les couleurs sont agrandies à la taille d'origine.
- **Les photos de téléphone sont remises à l'endroit**, car elles sont souvent enregistrées couchées.

---

# Utiliser le code

## Organisation

    Code/
      application.py         l'application graphique
      coloriser.py           colorisation en ligne de commande
      Dataset.py             images -> (L, ab), augmentation, découpage train / validation / test
      Modele.py              le U-Net et son chargement
      train.py               entraînement, sauvegarde du meilleur modèle en validation
      demo.py                mesures (validation ou test) et figure de comparaison
      comparer.py            comparaison de deux modèles image par image
      palette.py             palette de 64 couleurs (bonus)
      telecharger_fleurs.py  téléchargement du dataset dans Flowers/
    Exemples/                images d'exemple et capture de l'application
    Resultats/               un dossier par modèle entraîné : unet.pth, courbes.png, journal.txt
    requirements.txt

## Installation

Prérequis : **Python 3.12 ou plus récent** et **Git**. Le code utilise la carte graphique si
elle est compatible (NVIDIA, AMD ou Apple), sinon le processeur. Chaque script affiche
`Calcul sur : ...`.

1. Récupérer le projet :

       git clone https://github.com/sxlvrr/colorisation-fleurs.git
       cd colorisation-fleurs

2. Créer un environnement virtuel :

   | Windows | Linux / macOS |
   |---|---|
   | `python -m venv .venv` | `python3 -m venv .venv` |
   | `.venv\Scripts\activate` | `source .venv/bin/activate` |

3. Carte graphique (facultatif) : installer PyTorch avant l'étape 4, avec la commande de
   [pytorch.org](https://pytorch.org/get-started/locally/). Pour une carte AMD sous Windows, la
   version ROCm d'AMD a été testée avec une Radeon RX 7800 XT (Python 3.13) :

       pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1101]==2.15.0+rocm10.2.0"

   Sur Mac Apple Silicon, cette étape n'est pas nécessaire.

4. Installer les dépendances :

       pip install -r requirements.txt

5. Pour l'application, Tkinter est nécessaire. Il est déjà inclus sous Windows et avec l'installeur
   de python.org sur macOS. Sinon :

   | Système | Commande |
   |---|---|
   | Ubuntu, Debian | `sudo apt install python3-tk` |
   | Fedora | `sudo dnf install python3-tkinter` |
   | macOS avec Homebrew | `brew install python-tk` |

6. Pour entraîner ou évaluer seulement (pas pour colorier) : télécharger les images, environ
   330 Mo.

       python Code/telecharger_fleurs.py

## Colorier des images

Les modèles entraînés sont déjà dans `Resultats/`.

Avec l'application (le plus simple) :

    python Code/application.py

En ligne de commande :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/baseline_60ep/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`. Le modèle par
défaut est le modèle final.

## Mesurer les modèles (dataset requis)

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth
    python Code/comparer.py Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

`demo.py` donne Δab et chroma de chaque modèle, avec une figure de comparaison. `comparer.py`
compare deux modèles image par image. Les deux mesurent sur la **validation** par défaut ; ajouter
`--jeu test` pour le score final.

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

Options (valeur par défaut entre parenthèses) :
- `--epochs` (60), `--batch` (32), `--lr` (1e-3) ;
- `--perte` : `mse` ou `l1` (l1) ;
- `--augmentation` : `miroir`, `douce` ou `forte` (douce) ;
- `--graine` (0) : change le tirage au hasard, pour vérifier qu'un résultat n'en dépend pas ;
- `--limite` : nombre d'images, pour un essai rapide ;
- `--sortie` : dossier qui reçoit le meilleur modèle (`unet.pth`) et les courbes (`courbes.png`).
