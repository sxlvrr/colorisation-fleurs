import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Dataset import DOSSIER_RESULTATS, decoupage, lab_vers_rgb
from Modele import UNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poids", type=Path, default=DOSSIER_RESULTATS / "baseline_60ep" / "unet.pth")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU introuvable : activer .venv-gpu (voir README)"
    device = torch.device("cuda")
    modele = UNet().to(device)
    modele.load_state_dict(torch.load(args.poids, map_location=device))
    modele.eval()

    _, _, test = decoupage()

    # Metriques sur tout le test, en vraies unites Lab (d'ou le * 128)
    delta_modele = delta_gris = chroma_predite = chroma_reelle = 0.0
    with torch.inference_mode():
        for X, y in tqdm(DataLoader(test, batch_size=32)):
            y = y * 128
            prediction = modele(X.to(device)).cpu() * 128
            n = len(X) / len(test)
            delta_modele += (prediction - y).norm(dim=1).mean().item() * n
            delta_gris += y.norm(dim=1).mean().item() * n  # si on predisait a = b = 0
            chroma_predite += prediction.norm(dim=1).mean().item() * n
            chroma_reelle += y.norm(dim=1).mean().item() * n

    print(f"Delta ab moyen  : modele {delta_modele:.2f} | image grise {delta_gris:.2f}")
    print(f"Chroma moyenne  : predite {chroma_predite:.2f} | reelle {chroma_reelle:.2f}")

    # Toujours les 6 memes images de test, pour comparer les experiences
    figure, axes = plt.subplots(6, 3, figsize=(8, 16))
    for ligne, index in enumerate(range(6)):
        X, y = test[index]
        with torch.inference_mode():
            prediction = modele(X.unsqueeze(0).to(device))[0].cpu()
        axes[ligne, 0].imshow(X[0], cmap="gray", vmin=0, vmax=1)
        axes[ligne, 1].imshow(lab_vers_rgb(X, prediction))
        axes[ligne, 2].imshow(lab_vers_rgb(X, y))
    for colonne, titre in enumerate(["Entree", "Colorisee", "Originale"]):
        axes[0, colonne].set_title(titre)
    for axe in axes.flat:
        axe.axis("off")
    plt.tight_layout()
    plt.savefig(args.poids.with_name("comparaison.png"))
    plt.show()


if __name__ == "__main__":
    main()
