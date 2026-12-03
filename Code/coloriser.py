"""Colorise n'importe quelle image (en couleur ou en noir et blanc) avec un modele entraine.

    python Code/coloriser.py ma_photo.jpg
Cree ma_photo_colorisee.png a cote de l'image, a sa taille d'origine.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kornia.color import lab_to_rgb, rgb_to_lab
from PIL import Image

from Dataset import DOSSIER_RESULTATS
from Modele import UNet

TAILLE = 128  # taille des images vues pendant l'entrainement


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+", help="une ou plusieurs images")
    parser.add_argument("--poids", type=Path, default=DOSSIER_RESULTATS / "baseline_60ep" / "unet.pth")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU introuvable : activer .venv-gpu (voir README)"
    device = torch.device("cuda")
    modele = UNet().to(device)
    modele.load_state_dict(torch.load(args.poids, map_location=device))
    modele.eval()

    for chemin in args.images:
        # 1. On ne garde que la luminosite L, a la taille d'origine (une image deja grise marche aussi)
        rgb = torch.from_numpy(np.array(Image.open(chemin).convert("RGB"))).permute(2, 0, 1) / 255.0
        L = rgb_to_lab(rgb.to(device))[:1]                       # (1,H,W), dans [0,100]

        # 2. Le modele devine les couleurs a, b sur une version 128 x 128
        petit = F.interpolate(L[None] / 100.0, size=(TAILLE, TAILLE), mode="bilinear")
        with torch.inference_mode():
            ab = modele(petit) * 128.0                           # (1,2,128,128)

        # 3. On agrandit les couleurs a la taille d'origine : les details fins viennent de L
        ab = F.interpolate(ab, size=L.shape[1:], mode="bilinear")[0]
        couleur = lab_to_rgb(torch.cat([L, ab])).permute(1, 2, 0).cpu().numpy()

        sortie = chemin.with_name(chemin.stem + "_colorisee.png")
        Image.fromarray((couleur * 255).round().astype(np.uint8)).save(sortie)
        print("Enregistree :", sortie)


if __name__ == "__main__":
    main()
