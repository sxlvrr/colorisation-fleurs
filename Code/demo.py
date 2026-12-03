"""Mesure un ou plusieurs modeles sur le jeu de test, et les compare en images.

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Dataset import DOSSIER_RESULTATS, decoupage, lab_vers_rgb
from Modele import UNet, choisir_device


def charger(chemin, device):
    modele = UNet().to(device)
    modele.load_state_dict(torch.load(chemin, map_location=device))
    return modele.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poids", type=Path, nargs="+",
                        default=[DOSSIER_RESULTATS / "baseline_60ep" / "unet.pth"])
    args = parser.parse_args()

    device = choisir_device()
    # Chaque modele est nommé d'apres son dossier, par exemple "baseline_60ep"
    modeles = {chemin.parent.name: charger(chemin, device) for chemin in args.poids}
    _, _, test = decoupage()

    # Metriques sur tout le test
    delta = {nom: 0.0 for nom in modeles}
    chroma = {nom: 0.0 for nom in modeles}
    chroma_reelle = 0.0
    with torch.inference_mode():
        for X, y in tqdm(DataLoader(test, batch_size=32)):
            y = y * 128
            n = len(X) / len(test)
            chroma_reelle += y.norm(dim=1).mean().item() * n
            for nom, modele in modeles.items():
                prediction = modele(X.to(device)).cpu() * 128
                delta[nom] += (prediction - y).norm(dim=1).mean().item() * n
                chroma[nom] += prediction.norm(dim=1).mean().item() * n

    # Une image laissee grise (a = b = 0) a un Delta ab egal a la chroma des vraies images
    print(f"{'image grise':15} | Delta ab {chroma_reelle:6.2f} | chroma   0.00")
    for nom in modeles:
        print(f"{nom:15} | Delta ab {delta[nom]:6.2f} | chroma {chroma[nom]:6.2f}")
    print(f"{'vraies images':15} | Delta ab   0.00 | chroma {chroma_reelle:6.2f}")

    # Toujours les 6 memes images de test, pour comparer les experiences
    titres = ["Entree", *modeles, "Originale"]
    figure, axes = plt.subplots(6, len(titres), figsize=(2.7 * len(titres), 16))
    for ligne in range(6):
        X, y = test[ligne]
        axes[ligne, 0].imshow(X[0], cmap="gray", vmin=0, vmax=1)
        for colonne, modele in enumerate(modeles.values(), start=1):
            with torch.inference_mode():
                prediction = modele(X.unsqueeze(0).to(device))[0].cpu()
            axes[ligne, colonne].imshow(lab_vers_rgb(X, prediction))
        axes[ligne, -1].imshow(lab_vers_rgb(X, y))
    for colonne, titre in enumerate(titres):
        axes[0, colonne].set_title(titre)
    for axe in axes.flat:
        axe.axis("off")
    plt.tight_layout()

    # Un seul modele : figure a cote de ses poids. Plusieurs : figure commune dans Resultats/
    if len(args.poids) == 1:
        sortie = args.poids[0].with_name("comparaison.png")
    else:
        sortie = DOSSIER_RESULTATS / "comparaison_modeles.png"
    plt.savefig(sortie)
    print("Figure enregistree :", sortie)
    plt.show()


if __name__ == "__main__":
    main()
