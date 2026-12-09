"""Mesure un ou plusieurs modeles, et les compare en images.

    python Code/demo.py
    python Code/demo.py --poids Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth
    python Code/demo.py --jeu test    # score final, une fois le modele choisi

Les mesures se font sur la validation par defaut : c'est elle qui sert a choisir entre les
modeles. Le test reste de cote jusqu'au choix final.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from coloriser import POIDS_PAR_DEFAUT
from Dataset import DOSSIER_RESULTATS, decoupage, lab_vers_rgb
from Modele import charger_modele, choisir_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poids", type=Path, nargs="+", default=[POIDS_PAR_DEFAUT])
    parser.add_argument("--jeu", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    device = choisir_device()
    # Chaque modele est nomme d'apres son dossier, par exemple "baseline_60ep"
    modeles = {chemin.parent.name: charger_modele(chemin, device) for chemin in args.poids}
    _, val, test = decoupage()
    jeu = val if args.jeu == "validation" else test

    # Metriques sur tout le jeu choisi
    print(f"Mesures sur le jeu de {args.jeu} ({len(jeu)} images)")
    delta = {nom: 0.0 for nom in modeles}
    chroma = {nom: 0.0 for nom in modeles}
    chroma_reelle = 0.0
    with torch.inference_mode():
        for X, y in tqdm(DataLoader(jeu, batch_size=32)):
            y = y * 128
            n = len(X) / len(jeu)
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

    # Toujours les 6 memes images de test, comme le conseille le sujet, pour illustrer les experiences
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
