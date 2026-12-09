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

# Plus petit recadrage possible, en part du petit cote de l'image
ZOOM_MIN = {"douce": 0.8, "forte": 0.6}


class FlowersDataset(Dataset):
    """Renvoie X = canal L (1,H,W) et y = canaux a,b (2,H,W), normalises."""

    def __init__(self, dossier=DOSSIER_FLEURS, taille=128, augmentation=None):
        """augmentation : None (validation, test), "miroir", "douce" (miroir + petit zoom et decalage)
        ou "forte" (miroir + grand zoom, decalage et bruit)."""
        self.fichiers = sorted(Path(dossier).glob("*.jpg"))
        self.taille = taille
        self.augmentation = augmentation

    def __len__(self):
        return len(self.fichiers)

    def __getitem__(self, index):
        image = Image.open(self.fichiers[index]).convert("RGB")
        # Les transformations sont faites sur l'image RGB, avant la separation : X et y restent alignes
        if self.augmentation in ZOOM_MIN:
            # Zoom et decalage aleatoires : un carre de 60 (ou 80) a 100 % du petit cote, place au hasard
            zoom_min = ZOOM_MIN[self.augmentation]
            cote = int(min(image.size) * (zoom_min + (1 - zoom_min) * torch.rand(1).item()))
            gauche = torch.randint(image.width - cote + 1, (1,)).item()
            haut = torch.randint(image.height - cote + 1, (1,)).item()
            image = image.crop((gauche, haut, gauche + cote, haut + cote))
            image = image.resize((self.taille, self.taille), Image.BICUBIC)
        else:
            # Recadrage au centre puis redimensionnement, sans deformer la fleur
            image = ImageOps.fit(image, (self.taille, self.taille))
        if self.augmentation and torch.rand(1).item() < 0.5:
            image = ImageOps.mirror(image)

        X, y = image_vers_tenseurs(image)
        if self.augmentation == "forte":
            # Leger bruit sur l'entree seulement : la reponse attendue (a,b) ne change pas
            X = (X + 0.02 * torch.randn_like(X)).clamp(0, 1)
        return X, y


def image_vers_tenseurs(image):
    """Image PIL RGB -> X = L (1,H,W) dans [0,1] et y = a,b (2,H,W) dans [-1,1]."""
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1) / 255.0
    lab = rgb_to_lab(rgb)
    return lab[:1] / 100.0, lab[1:] / 128.0   # L : [0,100] -> [0,1] | a,b : [-128,127] -> [-1,1]


def lab_vers_rgb(X, y):
    """Operation inverse : tenseurs normalises -> image RGB (H,W,3) dans [0,1]."""
    rgb = lab_to_rgb(torch.cat([X * 100.0, y * 128.0]))
    return rgb.permute(1, 2, 0).detach().cpu().numpy()


def decoupage(taille=128, augmentation="miroir"):
    """80 % entrainement, 10 % validation, 10 % test, toujours les memes.
    L'augmentation ne concerne que l'entrainement."""
    complet_train = FlowersDataset(taille=taille, augmentation=augmentation)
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

    # Avec l'augmentation (entrainement), memes tailles et memes plages de valeurs
    X_aug, y_aug = train[0]
    assert X_aug.shape == (1, 128, 128) and y_aug.shape == (2, 128, 128)
    assert 0 <= X_aug.min() and X_aug.max() <= 1 and y_aug.abs().max() <= 1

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
    plt.show()
