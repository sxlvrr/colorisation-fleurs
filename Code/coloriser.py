"""Colorise n'importe quelle image (en couleur ou en noir et blanc) avec un modele entraine.

    python Code/coloriser.py ma_photo.jpg
Cree ma_photo_colorisee.png a cote de l'image, a sa taille d'origine.
Sans ligne de commande : python Code/application.py
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from Dataset import DOSSIER_RESULTATS, image_vers_tenseurs, lab_vers_rgb
from Modele import charger_modele, choisir_device

TAILLE = 128  # taille des images vues pendant l'entrainement
POIDS_PAR_DEFAUT = DOSSIER_RESULTATS / "l1_douce_60ep" / "unet.pth"  # modele final (L1 + augmentation douce)


def ouvrir(chemin):
    """Ouvre une image, tournee comme elle s'affiche (les photos de telephone indiquent leur sens a part)."""
    return ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")


def coloriser(image, modele, device):
    """Image PIL RGB de taille quelconque -> (entree en gris, image colorisee), tableaux (H,W,3) dans [0,1]."""
    # 1. Le modele travaille sur une petite version : petit cote a 128 comme a l'entrainement,
    #    sans deformer l'image, et des cotes multiples de 8 pour les 3 reductions du U-Net
    largeur, hauteur = image.size
    echelle = TAILLE / min(largeur, hauteur)
    petite = image.resize((max(8, round(largeur * echelle / 8) * 8),
                           max(8, round(hauteur * echelle / 8) * 8)), Image.BICUBIC)
    with torch.inference_mode():
        X_petit, _ = image_vers_tenseurs(petite)  # seul L est garde : une image deja grise marche aussi
        ab = modele(X_petit[None].to(device)).cpu()

        # 2. Les couleurs sont agrandies a la taille d'origine : les details fins viennent du vrai L
        X, _ = image_vers_tenseurs(image)
        ab = F.interpolate(ab, size=X.shape[1:], mode="bilinear")[0]
        return lab_vers_rgb(X, torch.zeros_like(ab)), lab_vers_rgb(X, ab)


def vers_image(tableau):
    """Tableau (H,W,3) dans [0,1] -> image PIL."""
    return Image.fromarray((tableau * 255).round().astype(np.uint8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+", help="une ou plusieurs images")
    parser.add_argument("--poids", type=Path, default=POIDS_PAR_DEFAUT)
    args = parser.parse_args()

    device = choisir_device()
    modele = charger_modele(args.poids, device)
    for chemin in args.images:
        _, couleur = coloriser(ouvrir(chemin), modele, device)
        sortie = chemin.with_name(chemin.stem + "_colorisee.png")
        vers_image(couleur).save(sortie)
        print("Enregistree :", sortie)


if __name__ == "__main__":
    main()
