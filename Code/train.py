import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # on enregistre les figures sans ouvrir de fenetre
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from Dataset import DOSSIER_RESULTATS, decoupage
from Modele import UNet


def une_epoque(modele, loader, critere, device, optimiseur=None):
    """Avec un optimiseur : entrainement. Sans : simple mesure (validation)."""
    entrainement = optimiseur is not None
    modele.train(entrainement)  # important pour la BatchNorm
    somme, nombre = 0.0, 0
    with torch.set_grad_enabled(entrainement):
        for X, y in tqdm(loader, leave=False):
            X, y = X.to(device), y.to(device)
            loss = critere(modele(X), y)          # 1. propagation avant + erreur
            if entrainement:
                optimiseur.zero_grad()            # 2. remise a zero des gradients
                loss.backward()                   # 3. retropropagation
                optimiseur.step()                 # 4. mise a jour des poids
            somme += loss.item() * len(X)
            nombre += len(X)
    return somme / nombre


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--limite", type=int, help="nombre d'images, pour un essai rapide")
    parser.add_argument("--sortie", type=Path, default=DOSSIER_RESULTATS / "essai")
    args = parser.parse_args()

    torch.manual_seed(0)
    assert torch.cuda.is_available(), "GPU introuvable : activer .venv-gpu (voir README)"
    device = torch.device("cuda")

    train, val, _ = decoupage()  # le test n'est jamais touche ici
    if args.limite:
        train = Subset(train, range(min(args.limite, len(train))))
        val = Subset(val, range(min(args.limite, len(val))))
    train_loader = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=4,
                              persistent_workers=True)
    val_loader = DataLoader(val, batch_size=args.batch, num_workers=2, persistent_workers=True)

    modele = UNet().to(device)
    critere = nn.MSELoss()
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=args.lr, weight_decay=1e-2)

    args.sortie.mkdir(parents=True, exist_ok=True)
    historique_train, historique_val = [], []
    meilleure = float("inf")

    for epoque in range(1, args.epochs + 1):
        perte_train = une_epoque(modele, train_loader, critere, device, optimiseur)
        perte_val = une_epoque(modele, val_loader, critere, device)
        historique_train.append(perte_train)
        historique_val.append(perte_val)
        message = f"Epoque {epoque}/{args.epochs} | train {perte_train:.5f} | val {perte_val:.5f}"

        # On garde le meilleur modele en validation, pas forcement le dernier
        if perte_val < meilleure:
            meilleure = perte_val
            torch.save(modele.state_dict(), args.sortie / "unet.pth")
            message += " | sauvegarde"
        print(message)

        plt.figure()
        plt.plot(range(1, epoque + 1), historique_train, label="train")
        plt.plot(range(1, epoque + 1), historique_val, label="validation")
        plt.xlabel("Epoque")
        plt.ylabel("MSE")
        plt.legend()
        plt.savefig(args.sortie / "courbes.png")
        plt.close()


if __name__ == "__main__":
    main()
