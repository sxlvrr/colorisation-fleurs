# Colorisation automatique d'images de fleurs

Projet ICO4108 Machine Learning (ESIEA). Un réseau U-Net, écrit en PyTorch, reçoit une
image en noir et blanc et prédit ses couleurs. Une application graphique permet de
coloriser ses propres images sans ligne de commande. Ce README tient lieu de rapport : la
première partie présente la démarche et les résultats, la seconde explique comment utiliser
le code.

| Entrée | Colorisée par le modèle |
|---|---|
| ![](Exemples/fleur_noir_et_blanc.jpg) | ![](Exemples/fleur_noir_et_blanc_colorisee.png) |

**En bref.** Un U-Net entraîné avec la MSE colorise correctement les fleurs, mais avec des
couleurs ternes, parce que la MSE fait la moyenne des couleurs possibles. Deux améliorations,
chacune mesurée séparément puis combinées, donnent le modèle final : la **perte L1** (des couleurs
plus vives) et une **augmentation douce des données** (moins de surapprentissage). Sur le jeu de
test, jamais utilisé avant le choix final, l'erreur de couleur baisse de 4 % et le modèle final
fait mieux que la référence sur 62 % des images.

**Les expériences, en un coup d'œil** (Δab : erreur de couleur, plus bas = mieux ; mesures sur la validation)

| Question | Expérience | Réponse | Section |
|---|---|---|---|
| Quel point de départ ? | U-Net + MSE, 60 époques | Δab 20,16, couleurs ternes | 7 |
| Entraîner plus longtemps suffit-il ? | 20 contre 60 époques | Non : plus précis, pas plus coloré | 8 |
| La perte L1 ravive-t-elle les couleurs ? | L1 au lieu de MSE | Oui (+6 % de chroma), mais des taches | 9 |
| Réduire le surapprentissage aide-t-il ? | Augmentation forte, puis douce | Forte : non (Δab 23,47). Douce : oui (Δab 19,82) | 10 |
| Les deux gains s'additionnent-ils ? | L1 + augmentation douce | Oui : meilleur modèle (Δab 19,51) | 11 |
| Quel score réel ? | Modèle final sur le test | Δab 19,20 contre 20,09 pour la référence | 12 |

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
- **Découpage** : 6 551 images d'entraînement (80 %), 819 de validation (10 %),
  819 de test (10 %), toujours les mêmes.
  - l'**entraînement** sert à apprendre ;
  - la **validation** sert à choisir : le meilleur moment pour arrêter, puis le meilleur modèle ;
  - le **test** n'est utilisé qu'une fois, à la fin, pour donner le score du modèle choisi
    (section 12). Comme un examen dont on ne regarde pas le sujet avant le jour J.
- **Augmentation** : sur l'entraînement uniquement, une image sur deux est retournée en miroir.
  Une fleur retournée reste une fleur plausible, ce qui donne plus de variété au réseau. La
  section 10 ajoute d'autres transformations pour lutter contre le surapprentissage.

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
- **Les connexions directes** recopient les informations fines de la descente vers la montée.
  D'après le sujet, elles aident à garder les couleurs dans les contours. Nous n'avons pas
  entraîné de version sans elles pour le vérifier.
- Chaque bloc enchaîne deux fois Convolution 3 × 3, BatchNorm et ReLU. La sortie passe par une
  **tanh**, qui donne des valeurs dans [-1, 1], comme a et b normalisés.

Le modèle compte 1,9 million de paramètres (`Code/Modele.py`). Il n'a que des convolutions :
il accepte donc des images de n'importe quelle taille (multiple de 8), ce que l'application
utilise pour ne pas déformer les photos.

## 5. Entraînement

- Optimiseur **AdamW**, taux d'apprentissage 10⁻³, weight decay 10⁻², lots de 32 images.
- **60 époques**, environ 30 minutes sur une carte AMD Radeon RX 7800 XT.
- À chaque époque, on mesure l'erreur sur la validation et on **garde le meilleur modèle**
  en validation, pas forcément le dernier.

## 6. Comment mesurer la qualité

La perte seule ne suffit pas : deux colorisations très différentes peuvent être aussi
plausibles l'une que l'autre. Nous mesurons donc deux grandeurs, en vraies unités Lab :

- **Δab** : la distance moyenne entre la couleur prédite et la vraie couleur, pixel par pixel,
  √((a − â)² + (b − b̂)²). Plus elle est basse, plus le modèle est fidèle.
- **Chroma** : l'intensité moyenne des couleurs prédites, √(â² + b̂²). Elle mesure si les couleurs
  sont vives ou ternes. Les vraies images sont à 31,5.

Comme point de comparaison, une image laissée grise (a = b = 0) obtient un Δab de 31,5 avec une
chroma de 0. Un modèle utile doit faire nettement mieux.

Sauf mention contraire, **tous les chiffres des sections 7 à 11 sont mesurés sur les 819 images
de validation** (`python Code/demo.py`), puisque ce sont eux qui servent à choisir. Les chiffres
seuls ne suffisant pas, chaque expérience est aussi comparée en images, toujours sur les mêmes
6 images de test, comme le conseille le sujet.

Pour savoir si un écart entre deux modèles est réel ou dû au hasard du choix des images,
`Code/comparer.py` compare les deux modèles image par image. Il compte les images où le nouveau
modèle fait mieux, et donne un **intervalle à 95 %** sur l'écart moyen de Δab : si cet intervalle
ne contient pas 0, la différence est très probablement réelle sur ce type d'images.

## 7. Résultats de la référence : U-Net + MSE

La première version utilise la **MSE** (erreur quadratique moyenne) comme fonction de coût.

| Modèle | Δab ↓ | Chroma |
|---|---|---|
| Image laissée grise | 31,47 | 0 |
| U-Net + MSE, 20 époques | 22,59 | 24,06 |
| U-Net + MSE, 60 époques | 20,16 | 24,64 |
| *Vraies images* | *0* | *31,47* |

**Courbes d'apprentissage (60 époques)**

![Courbes MSE](Resultats/baseline_60ep/courbes.png)

L'erreur d'entraînement baisse régulièrement. L'erreur de validation baisse aussi, mais de plus
en plus lentement et en zigzag : elle vaut 0,024 à l'époque 35 et 0,022 à l'époque 60. L'écart
entre les deux courbes se creuse : à la fin, l'erreur sur la validation est presque le double de
celle sur l'entraînement (0,0217 contre 0,0121). C'est le signe d'un début de
**surapprentissage**, traité à la section 10.

**Exemples sur le test** (Entrée, 20 époques, 60 époques, Originale)

![Comparaison 20 et 60 époques](Resultats/comparaison_20ep_60ep.png)

Ce qui marche :
- Les **feuillages** sont verts et les **fleurs** reçoivent la bonne famille de couleur.
- Les **contours** sont respectés : la couleur ne déborde presque pas.

## 8. Limites

**Des couleurs ternes et décalées.** La chroma prédite (24,6) reste bien en dessous de la
réalité (31,5). Sur les images, les feuillages sont vert olive au lieu d'un vert franc, le jaune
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

**Le modèle ne connaît que les fleurs.** Sur une photo de chat, il colorie le museau en rose-violet,
comme un pétale (image produite par le modèle final). Il ne sait colorier que ce qui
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
graine, 60 époques.

| Modèle | Δab ↓ | Chroma |
|---|---|---|
| U-Net + MSE, 60 époques | 20,16 | 24,64 |
| **U-Net + L1, 60 époques** | **19,90** | **26,12** |
| *Vraies images* | *0* | *31,47* |

La chroma gagne 6 % : l'écart avec les vraies couleurs passe de 6,8 à 5,4, soit un cinquième du
retard rattrapé. C'est plus du double du gain obtenu en entraînant trois fois plus longtemps
(section 8, +2 %). En revanche, le Δab ne baisse que de 1,3 %.

**Vérification image par image.** La L1 est meilleure sur 435 images de validation sur 819
(53 %). L'écart moyen est de −0,26, avec un intervalle à 95 % de [−0,52 ; +0,00] : l'intervalle
touche 0, donc **on ne peut pas affirmer que la L1 est plus fidèle**. Son vrai apport est la
vivacité des couleurs.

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

## 10. Lutter contre le surapprentissage

**Le problème.** Un modèle **surapprend** quand il apprend par cœur ses images d'entraînement
au lieu d'apprendre des règles générales, comme un élève qui apprendrait les corrigés des
annales sans comprendre la méthode. Le signe : l'erreur baisse beaucoup plus sur l'entraînement
que sur la validation. C'est ce qu'on voit à la section 7 (0,0121 contre 0,0217).

**Les solutions vues en cours** (activité CIFAR-10) :
- la **BatchNorm** : déjà présente dans chaque bloc du U-Net ;
- le **Dropout** : le cours le conseille surtout pour les couches denses, que notre U-Net n'a
  pas, et prévient qu'il se combine mal avec la BatchNorm. Nous ne l'avons pas utilisé ;
- la **data augmentation** : modifier un peu les images à chaque passage, pour que le réseau ne
  voie jamais deux fois exactement la même. C'est la piste retenue.

**Une contrainte propre à la colorisation.** Les transformations ne doivent pas changer les
couleurs : la couleur est la réponse à trouver. Changer la teinte d'un bouton d'or en bleu
apprendrait au réseau une fausse réponse. Nous n'utilisons donc que des transformations qui
déplacent les pixels sans changer leur couleur, faites sur l'image avant la séparation en L et
a, b, pour que l'entrée et la réponse restent alignées :
- le **miroir** (déjà utilisé) ;
- un **zoom et un décalage** : on découpe au hasard un carré plus petit que l'image, puis on le
  ramène à 128 × 128. La fleur apparaît plus grande et ailleurs dans le cadre ;
- un léger **bruit** ajouté à l'entrée L seulement, comme dans le cours.

Nous avons essayé deux dosages, avec la MSE, 60 époques, et tout le reste identique :
- **forte** : carré de 60 à 100 % du petit côté de l'image, et bruit ;
- **douce** : carré de 80 à 100 % du petit côté, sans bruit.

| Modèle (MSE, 60 époques) | Δab ↓ | Chroma | Erreur entraînement / validation |
|---|---|---|---|
| Miroir seul (référence) | 20,16 | 24,64 | 0,0121 / 0,0217 |
| Augmentation forte | 23,47 | 23,41 | 0,0236 / 0,0281 |
| **Augmentation douce** | **19,82** | 24,45 | 0,0175 / 0,0201 |

**Courbes d'apprentissage** (forte à gauche, douce à droite)

| Forte | Douce |
|---|---|
| ![](Resultats/forte_60ep/courbes.png) | ![](Resultats/douce_60ep/courbes.png) |

**L'augmentation forte est un échec instructif.** Elle réduit bien le surapprentissage :
l'écart entre les deux erreurs est divisé par deux. Mais le modèle est nettement moins bon
(Δab +16 %, meilleur que la référence sur 29 % des images seulement). Sa courbe de validation
est très agitée et descend encore à l'époque 60 : l'exercice est devenu trop difficile pour
être appris en 60 époques. Le remède était plus fort que le mal, car la référence surapprenait
peu (sa validation baissait encore à la fin).

**L'augmentation douce est le bon dosage.** Les deux courbes restent proches tout au long de
l'entraînement : le surapprentissage a presque disparu. La validation atteint 0,0201 au lieu de
0,0217, et le Δab baisse de 1,7 %. Image par image, elle fait mieux que la référence sur 434
images sur 819 (53 %), avec un intervalle à 95 % de [−0,59 ; −0,10] : cette fois, l'intervalle
ne contient pas 0, **le gain est réel**. Il reste petit, et la chroma ne bouge pas : les couleurs
sont plus justes, pas plus vives.

**Exemples sur le test** (Entrée, référence, forte, douce, Originale)

![Comparaison des augmentations](Resultats/comparaison_augmentation.png)

- **Douce** : le bouton d'or (4ᵉ ligne) devient jaune au lieu d'orange, la fritillaire (1ʳᵉ ligne)
  prend un rouge vineux plus proche de la réalité que le violet de la référence, et le pavot
  (5ᵉ ligne) reste jaune-orangé.
- **Forte** : les couleurs sont délavées et tirent vers le beige, en particulier le bouton d'or
  et le pavot, presque blancs.

## 11. Combiner les deux améliorations : L1 + augmentation douce

**L'idée.** Les deux améliorations agissent sur des choses différentes : la L1 change ce que le
réseau cherche à prédire (la couleur la plus probable plutôt qu'un mélange), l'augmentation
douce change les images qu'il voit (pour moins apprendre par cœur). Elles devraient donc
s'additionner. Nous avons entraîné un modèle avec les deux à la fois, 60 époques.

| Modèle (60 époques) | Δab ↓ | Chroma |
|---|---|---|
| MSE, miroir (référence) | 20,16 | 24,64 |
| L1, miroir | 19,90 | 26,12 |
| MSE, augmentation douce | 19,82 | 24,45 |
| **L1, augmentation douce** | **19,51** | 25,42 |
| *Vraies images* | *0* | *31,47* |

**Le meilleur Δab, et des gains réels.** Image par image, la combinaison fait mieux que chacun
des autres modèles, et aucun intervalle à 95 % ne contient 0 :

| Comparé à | Images meilleures | Écart moyen de Δab | Intervalle à 95 % |
|---|---|---|---|
| Référence | 490 / 819 (60 %) | −0,66 | [−0,91 ; −0,40] |
| L1 seule | 437 / 819 (53 %) | −0,40 | [−0,66 ; −0,14] |
| Augmentation douce seule | 480 / 819 (59 %) | −0,31 | [−0,52 ; −0,10] |

La chroma (25,4) se place entre celle de la L1 seule (26,1) et celle de la référence (24,6) :
les couleurs sont plus vives qu'au départ, un peu moins qu'avec la L1 seule.

**Courbes d'apprentissage (L1 + augmentation douce)**

![Courbes L1 + douce](Resultats/l1_douce_60ep/courbes.png)

Les deux courbes restent proches jusqu'au bout : à la fin, l'erreur de validation n'est que 7 %
au-dessus de celle d'entraînement (0,0967 contre 0,0908), contre 29 % pour la L1 seule
(0,0990 contre 0,0769). Le surapprentissage a presque disparu.

**Exemples sur le test** (Entrée, référence, L1, douce, L1 + douce, Originale)

![Comparaison L1 + douce](Resultats/comparaison_l1_douce.png)

- Le **bouton d'or** (4ᵉ ligne) est jaune, comme avec la L1 seule, et sans la petite tache verte.
- La **fritillaire** (1ʳᵉ ligne) a le rouge vineux de l'originale.
- Le **pavot** (5ᵉ ligne) sort encore presque blanc : c'est le défaut de la L1 (section 9), que
  l'augmentation ne corrige pas. Une tache rouge apparaît aussi sur le sol, en bas du **glaïeul**.
- Le **bougainvillier** (2ᵉ ligne) reste rose au lieu de lilas, comme avec tous les modèles.

## 12. Choix du modèle et score final sur le test

**Le choix.** Le modèle final est celui qui a le plus petit Δab sur la validation, avec un gain
réel sur tous les autres : **L1 + augmentation douce** (`Resultats/l1_douce_60ep/`). C'est lui
qu'utilisent par défaut l'application et `coloriser.py`.

**Le score final.** Une fois ce choix fait, et seulement alors, nous avons mesuré les modèles sur
les 819 images de test (`python Code/demo.py --jeu test`) :

| Modèle | Δab ↓ | Chroma |
|---|---|---|
| Image laissée grise | 31,40 | 0 |
| MSE, miroir (référence) | 20,09 | 24,43 |
| L1, miroir | 19,75 | 25,89 |
| MSE, augmentation douce | 19,57 | 24,39 |
| **L1, augmentation douce (modèle final)** | **19,20** | **25,32** |
| *Vraies images* | *0* | *31,40* |

Le classement est le même que sur la validation : le choix ne dépendait pas du hasard des
images de validation. Par rapport à la référence, le modèle final baisse le Δab de 4 % et
augmente la chroma de 4 %. Image par image, il fait mieux sur 508 images de test sur 819 (62 %),
avec un intervalle à 95 % de [−1,18 ; −0,61].

**Ce qui reste à faire.** Le gain est réel mais modeste : la chroma (25,3) reste loin de celle
des vraies images (31,4). Les couleurs restent un peu ternes, et la L1 laisse des taches quand
le réseau hésite.

## 13. Exploration : une palette de 64 couleurs

Cette partie prépare la piste « classification » de la conclusion. Elle n'a pas servi à
entraîner de modèle.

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

## 14. L'application

Pour exploiter le modèle sans écrire de code, `Code/application.py` ouvre une fenêtre :
- **Ouvrir une image...** : choisir une photo sur l'ordinateur (couleur ou noir et blanc,
  de n'importe quelle taille) ;
- **Modèle** : choisir parmi les modèles entraînés présents dans `Resultats/` ; l'image ouverte
  est recolorisée aussitôt, ce qui permet de comparer les expériences ;
- **Enregistrer...** : sauvegarder l'image colorisée.

La fenêtre montre côte à côte l'image originale, ce que le modèle reçoit (le canal L seul) et
le résultat.

![Application](Exemples/application.png)

Quelques choix de conception :
- **Tkinter**, l'outil d'interface fourni avec Python : aucune bibliothèque à installer en plus,
  et le même code fonctionne sous Windows, macOS et Linux.
- **L'image n'est pas déformée.** Le modèle reçoit une version dont le petit côté mesure 128
  pixels, comme à l'entraînement, en gardant les proportions. Les couleurs prédites sont ensuite
  agrandies à la taille d'origine et combinées avec le vrai L : les détails fins restent nets.
- **Les photos de téléphone sont remises à l'endroit.** Un téléphone enregistre souvent la photo
  couchée, avec une note qui indique comment la tourner. Sans en tenir compte, le modèle verrait
  la fleur à l'envers.

## 15. Conclusion

Nous avons construit une chaîne complète de colorisation : préparation des données en Lab,
U-Net, entraînement, mesures, et une application pour coloriser ses propres images.

La démarche a suivi un fil : constater un défaut (des couleurs ternes), en trouver la cause (la
MSE fait des moyennes, et entraîner plus longtemps n'y change rien), puis tester des solutions
une par une, en ne changeant qu'une chose à la fois. La perte L1 ravive les couleurs. Une
augmentation douce des données réduit le surapprentissage, alors qu'une augmentation trop forte
dégrade le modèle : la dose compte. Les deux combinées donnent le modèle final, choisi sur la
validation et confirmé sur le test.

**Limites de l'étude.** Chaque modèle n'a été entraîné qu'une fois. Un autre tirage au hasard
(option `--graine`) donnerait des chiffres un peu différents ; les intervalles à 95 % ne tiennent
compte que du choix des images, pas de ce hasard d'entraînement.

**Pistes pour aller plus loin :**
- **Traiter la colorisation comme une classification** : choisir une couleur parmi une palette,
  en décidant a et b ensemble, et donner plus de poids aux couleurs rares. Cela répondrait aux
  deux défauts restants (couleurs ternes, taches de la L1). La palette de 64 couleurs est déjà
  construite par K-means (section 13).
- **Un encodeur pré-entraîné** (ResNet18), qui reconnaît déjà beaucoup d'objets et devrait
  mieux deviner de quelle fleur il s'agit.
- **Un dataset plus varié**, pour coloriser autre chose que des fleurs.

---

# Partie 2 : Utiliser le code

## Organisation

    Code/
      application.py         application graphique : ouvrir, coloriser, enregistrer
      coloriser.py           colorise des images en ligne de commande
      Dataset.py             images -> (L, ab), augmentation, découpage train / validation / test
      Modele.py              le U-Net, son chargement, et le choix automatique GPU / processeur
      train.py               entraînement, sauvegarde du meilleur modèle en validation
      demo.py                métriques (validation ou test) + figure de comparaison
      comparer.py            compare deux modèles image par image
      telecharger_fleurs.py  télécharge le dataset dans Flowers/
      palette.py             palette de 64 couleurs par K-means (section 13)
    Exemples/                images pour essayer, leurs résultats, capture de l'application
    Resultats/               un dossier par modèle entraîné (unet.pth, courbes.png, journal.txt)
      baseline_20ep/         MSE, miroir, 20 époques
      baseline_60ep/         MSE, miroir, 60 époques (référence)
      l1_60ep/               L1, miroir, 60 époques
      forte_60ep/            MSE, augmentation forte, 60 époques
      douce_60ep/            MSE, augmentation douce, 60 époques
      l1_douce_60ep/         L1, augmentation douce, 60 époques
      comparaison_*.png      figures du rapport
      palette/               sortie de palette.py
    requirements.txt

`journal.txt` est l'affichage de `train.py` pendant l'entraînement, enregistré tel quel.

## Installation

Prérequis : **Python 3.12 ou plus récent** et **Git**. Fonctionne sous Windows, Linux et macOS,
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

**5. Pour l'application : Tkinter.** Il est déjà inclus dans Python sous Windows et avec
l'installeur de python.org sur macOS. Sinon :

| Système | Commande |
|---|---|
| Ubuntu, Debian | `sudo apt install python3-tk` |
| Fedora | `sudo dnf install python3-tkinter` |
| macOS avec Homebrew | `brew install python-tk` |

**6. Télécharger les images** (seulement pour entraîner ou évaluer, pas pour coloriser)

    python Code/telecharger_fleurs.py

Environ 330 Mo depuis le serveur d'Oxford, qui peut être lent.

## Vérifier l'installation

    python Code/Modele.py      # tailles en sortie de chaque bloc du U-Net
    python Code/Dataset.py     # découpage, augmentation, aller-retour RGB -> Lab -> RGB (dataset requis)

## Tester un modèle déjà entraîné

Les modèles entraînés sont fournis dans `Resultats/`. Rien à entraîner.

**Avec l'application** (le plus simple) :

    python Code/application.py

**En ligne de commande** (une ou plusieurs images) :

    python Code/coloriser.py Exemples/fleur_noir_et_blanc.jpg
    python Code/coloriser.py photo1.jpg photo2.png --poids Resultats/baseline_60ep/unet.pth

Le résultat est enregistré à côté de l'image, sous le nom `<nom>_colorisee.png`, à la taille
d'origine. Par défaut, le modèle utilisé est le modèle final (section 12).

## Évaluer (dataset requis)

**Mesurer un ou plusieurs modèles** : Δab et chroma de chaque modèle, et une figure sur les
6 images de test fixes. Avec un modèle, la figure est enregistrée sous `comparaison.png` à côté
des poids ; avec plusieurs, sous `Resultats/comparaison_modeles.png`.

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

**Comparer deux modèles image par image** (combien d'images sont meilleures, avec quel écart) :

    python Code/comparer.py Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

Les deux scripts mesurent sur la **validation** par défaut. Ajouter `--jeu test` pour le score
final, une fois le modèle choisi.

## Lancer un entraînement (dataset requis)

    python Code/train.py --epochs 2 --limite 200      # essai rapide, dans Resultats/essai
    python Code/train.py --sortie Resultats/mon_essai # réglages du modèle final (L1, augmentation douce)

Pour refaire les modèles fournis (environ 30 minutes chacun sur un bon GPU) :

    python Code/train.py --epochs 20 --sortie Resultats/baseline_20ep --augmentation miroir
    python Code/train.py --sortie Resultats/baseline_60ep --augmentation miroir
    python Code/train.py --sortie Resultats/l1_60ep --augmentation miroir --perte l1
    python Code/train.py --sortie Resultats/forte_60ep --augmentation forte
    python Code/train.py --sortie Resultats/douce_60ep --augmentation douce
    python Code/train.py --sortie Resultats/l1_douce_60ep --augmentation douce --perte l1

Options (valeur par défaut entre parenthèses) :
- `--epochs` (60), `--batch` (32), `--lr` (1e-3) ;
- `--perte` : `mse` ou `l1` (l1) ;
- `--augmentation` : `miroir`, `douce` ou `forte` (douce) ;
- `--graine` (0) : change l'initialisation du réseau et l'ordre des images ; utile pour vérifier
  qu'un résultat ne dépend pas du hasard ;
- `--limite` : nombre d'images, pour un essai rapide ;
- `--sortie` : dossier qui reçoit le meilleur modèle en validation (`unet.pth`) et les courbes
  de perte (`courbes.png`).
