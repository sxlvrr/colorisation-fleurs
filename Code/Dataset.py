from pathlib import Path

import numpy as np
import torch
from kornia.color import lab_to_rgb, rgb_to_lab
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, Subset

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_FLEURS = DOSSIER_PROJET / "Flowers"
DOSSIER_RESULTATS = DOSSIER_PROJET / "Resultats"


class FlowersDataset(Dataset):
    """Renvoie X = canal L (1,H,W) et y = canaux a,b (2,H,W), normalises."""

    def __init__(self, dossier=DOSSIER_FLEURS, taille=128, augmentation=False):
        self.fichiers = sorted(Path(dossier).glob("*.jpg"))
        self.taille = taille
        self.augmentation = augmentation

    def __len__(self):
        return len(self.fichiers)

    def __getitem__(self, index):
        image = Image.open(self.fichiers[index]).convert("RGB")
        # Recadrage au centre puis redimensionnement, sans deformer la fleur
        image = ImageOps.fit(image, (self.taille, self.taille))
        # Le miroir est applique avant la separation : X et y restent alignes
        if self.augmentation and torch.rand(1).item() < 0.5:
            image = ImageOps.mirror(image)

        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1) / 255.0  # (3,H,W) dans [0,1]
        lab = rgb_to_lab(rgb)                                               # (3,H,W)
        X = lab[:1] / 100.0   # L : [0,100]       -> [0,1]
        y = lab[1:] / 128.0   # a,b : [-128,127]  -> [-1,1]
        return X, y


def lab_vers_rgb(X, y):
    """Operation inverse : tenseurs normalises -> image RGB (H,W,3) dans [0,1]."""
    rgb = lab_to_rgb(torch.cat([X * 100.0, y * 128.0]))   # (3,H,W)
    return rgb.permute(1, 2, 0).detach().cpu().numpy()    # (H,W,3) pour matplotlib


def decoupage(taille=128):
    """80 % entrainement, 10 % validation, 10 % test, toujours les memes."""
    complet_train = FlowersDataset(taille=taille, augmentation=True)
    complet_eval = FlowersDataset(taille=taille)
    idx_train, idx_reste = train_test_split(range(len(complet_eval)), test_size=0.2, random_state=0)
    idx_val, idx_test = train_test_split(idx_reste, test_size=0.5, random_state=0)
    return (Subset(complet_train, idx_train),
            Subset(complet_eval, idx_val),
            Subset(complet_eval, idx_test))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader

    train, val, test = decoupage()
    print(len(train), "train,", len(val), "validation,", len(test), "test")
    assert not set(train.indices) & set(val.indices)
    assert not set(train.indices) & set(test.indices)
    assert not set(val.indices) & set(test.indices)

    X, y = next(iter(DataLoader(val, batch_size=8)))
    print("Shape X :", tuple(X.shape), "| Shape y :", tuple(y.shape))
    assert X.shape == (8, 1, 128, 128) and y.shape == (8, 2, 128, 128)
    assert 0 <= X.min() and X.max() <= 1 and y.abs().max() <= 1

    # L'aller-retour RGB -> Lab -> RGB doit redonner l'image de depart
    dataset = val.dataset
    originale = ImageOps.fit(Image.open(dataset.fichiers[val.indices[0]]).convert("RGB"), (128, 128))
    reconstruite = lab_vers_rgb(X[0], y[0])
    erreur = np.abs(reconstruite - np.asarray(originale) / 255).max()
    print(f"Erreur max de l'aller-retour : {erreur:.4f}")
    assert erreur < 0.02

    figure, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(X[0, 0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Entree : L")
    axes[1].imshow(reconstruite)
    axes[1].set_title("L + a,b reconstruits")
    axes[2].imshow(originale)
    axes[2].set_title("Originale")
    for axe in axes:
        axe.axis("off")
    plt.tight_layout()
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    plt.savefig(DOSSIER_RESULTATS / "verification_dataset.png")
    plt.show()
