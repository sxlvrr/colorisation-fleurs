import torch
import torch.nn as nn


def choisir_device():
    """La meilleure puce disponible : GPU NVIDIA ou AMD ("cuda"), GPU Apple ("mps"), sinon processeur."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Calcul sur :", device)
    return device


class BlocDescendant(nn.Module):
    def __init__(self, c_entree, c_sortie):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_entree, c_sortie, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_sortie),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_sortie, c_sortie, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_sortie),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)
        x_pool = self.pool(skip)
        return x_pool, skip


class BlocMontant(nn.Module):
    def __init__(self, c_entree, c_sortie):
        super().__init__()
        self.monte = nn.ConvTranspose2d(c_entree, c_sortie, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(2 * c_sortie, c_sortie, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_sortie),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_sortie, c_sortie, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_sortie),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.monte(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Entree (B,1,H,W) = L. Sortie (B,2,H,W) = a,b. H et W multiples de 8."""

    def __init__(self, base=32):
        super().__init__()
        # Descente : la resolution diminue, le nombre de canaux augmente
        self.bas1 = BlocDescendant(1, base)
        self.bas2 = BlocDescendant(base, 2 * base)
        self.bas3 = BlocDescendant(2 * base, 4 * base)
        # Goulet : on ne garde que les convolutions, le pooling est ignore
        self.goulet = BlocDescendant(4 * base, 8 * base).conv
        # Remontee : chaque bloc recoit le skip du bloc "miroir"
        self.haut3 = BlocMontant(8 * base, 4 * base)
        self.haut2 = BlocMontant(4 * base, 2 * base)
        self.haut1 = BlocMontant(2 * base, base)

        self.sortie = nn.Conv2d(base, 2, kernel_size=1)

    def forward(self, x):
        x, skip1 = self.bas1(x)
        x, skip2 = self.bas2(x)
        x, skip3 = self.bas3(x)
        x = self.goulet(x)
        x = self.haut3(x, skip3)
        x = self.haut2(x, skip2)
        x = self.haut1(x, skip1)
        return torch.tanh(self.sortie(x))  # dans [-1,1], comme y


def charger_modele(chemin, device):
    """Recree le U-Net, charge ses poids et le passe en mode evaluation."""
    modele = UNet().to(device)
    # weights_only : le fichier ne peut contenir que des poids, pas du code a executer
    modele.load_state_dict(torch.load(chemin, map_location=device, weights_only=True))
    return modele.eval()


if __name__ == "__main__":
    x_pool, skip = BlocDescendant(1, 32)(torch.randn(4, 1, 128, 128))
    assert x_pool.shape == (4, 32, 64, 64) and skip.shape == (4, 32, 128, 128)

    sortie = BlocMontant(64, 32)(torch.randn(4, 64, 64, 64), skip)
    assert sortie.shape == (4, 32, 128, 128)

    modele = UNet()
    ab = modele(torch.randn(4, 1, 128, 128))
    assert ab.shape == (4, 2, 128, 128) and ab.abs().max() <= 1
    print("Modele OK,", sum(p.numel() for p in modele.parameters()), "parametres")
