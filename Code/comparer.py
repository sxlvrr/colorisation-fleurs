"""Compare deux modeles image par image.

    python Code/comparer.py Resultats/baseline_60ep/unet.pth Resultats/l1_60ep/unet.pth

Pour chaque image, on calcule le Delta ab moyen de chaque modele. On compte ensuite
les images ou le second modele fait mieux que le premier. Comme demo.py, les mesures se
font sur la validation par defaut, et sur le test avec --jeu test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Dataset import decoupage
from Modele import charger_modele, choisir_device


def delta_par_image(chemin, device, loader):
    modele = charger_modele(chemin, device)
    resultats = []
    with torch.inference_mode():
        for X, y in loader:
            prediction = modele(X.to(device)).cpu() * 128
            ecart = (prediction - y * 128).norm(dim=1)          # (B,H,W)
            resultats.append(ecart.mean(dim=(1, 2)).numpy())    # une valeur par image
    return np.concatenate(resultats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("nouveau", type=Path)
    parser.add_argument("--jeu", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    device = choisir_device()
    _, val, test = decoupage()
    loader = DataLoader(val if args.jeu == "validation" else test, batch_size=32)

    ref = delta_par_image(args.reference, device, loader)
    new = delta_par_image(args.nouveau, device, loader)
    diff = new - ref  # negatif = le nouveau modele est meilleur

    print(f"Images ({args.jeu:10}): {len(ref)}")
    print(f"Delta ab moyen        : {args.reference.parent.name} {ref.mean():.2f} | {args.nouveau.parent.name} {new.mean():.2f}")
    print(f"Images meilleures     : {(diff < 0).sum()} / {len(diff)} ({(diff < 0).mean():.0%}) avec {args.nouveau.parent.name}")
    print(f"Difference moyenne    : {diff.mean():+.2f} (ecart type {diff.std():.2f})")
    # Intervalle de confiance a 95 % sur la difference moyenne (approximation normale)
    marge = 1.96 * diff.std() / np.sqrt(len(diff))
    print(f"Intervalle a 95 %     : [{diff.mean() - marge:+.2f} ; {diff.mean() + marge:+.2f}]")


if __name__ == "__main__":
    main()
