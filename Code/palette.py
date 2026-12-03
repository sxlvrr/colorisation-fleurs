"""OPTIONNEL (piste classification, mise de cote pour l'instant).
Construit la palette de couleurs (a,b) par K-means, sur les images d'entrainement seulement."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import KMeans

from Dataset import DOSSIER_RESULTATS, decoupage, lab_vers_rgb

DOSSIER_PALETTE = DOSSIER_RESULTATS / "palette"

K = 64                # nombre de couleurs de la palette
N_IMAGES = 500        # images tirees au hasard
N_PIXELS = 2000       # pixels tires au hasard par image


def main():
    rng = np.random.default_rng(0)
    train, _, _ = decoupage()
    dataset = train.dataset
    dataset.augmentation = False  # inutile ici : le miroir ne change pas les couleurs

    # 1. Echantillon de couleurs : 500 x 2000 = 1 000 000 de couples (a,b)
    echantillon = []
    for index in rng.choice(train.indices, N_IMAGES, replace=False):
        _, y = dataset[index]                          # (2,H,W), normalise
        ab = (y * 128).reshape(2, -1).T.numpy()        # (H*W, 2), vraies unites
        echantillon.append(ab[rng.choice(len(ab), N_PIXELS, replace=False)])
    echantillon = np.concatenate(echantillon)

    # 2. K-means : chaque centroide devient une couleur de la palette
    kmeans = KMeans(n_clusters=K, random_state=0).fit(echantillon)
    centres = kmeans.cluster_centers_.astype(np.float32)   # (K, 2)

    # 3. Frequence de chaque couleur : utile pour equilibrer la perte plus tard
    frequences = np.bincount(kmeans.labels_, minlength=K) / len(echantillon)

    DOSSIER_PALETTE.mkdir(parents=True, exist_ok=True)
    np.savez(DOSSIER_PALETTE / "palette.npz",centres=centres, frequences=frequences)

    # Erreur de quantification : distance moyenne entre un pixel et sa couleur de palette
    erreur = np.linalg.norm(echantillon - centres[kmeans.labels_], axis=1).mean()
    print(f"{K} couleurs | erreur de quantification moyenne : {erreur:.2f} (unites ab)")
    ordre = np.argsort(frequences)[::-1]
    print(f"Couleur la plus frequente : {frequences[ordre[0]]:.1%} | la plus rare : {frequences[ordre[-1]]:.2%}")
    print(f"Les 10 plus frequentes couvrent {frequences[ordre[:10]].sum():.0%} des pixels")

    # Affichage : chaque couleur placee dans le plan (a,b), taille = frequence
    # Les K couleurs vues comme une image de 1 x K pixels, luminosite fixee a 65 pour l'affichage
    L = torch.full((1, 1, K), 0.65)
    ab = torch.from_numpy(centres).T[:, None, :] / 128.0     # (2,1,K)
    couleurs = lab_vers_rgb(L, ab)[0]                         # (K,3)
    figure, (gauche, droite) = plt.subplots(1, 2, figsize=(13, 6))
    gauche.scatter(centres[:, 0], centres[:, 1], s=4000 * frequences + 20, c=couleurs, edgecolors="k")
    gauche.axhline(0, color="gray", lw=0.5)
    gauche.axvline(0, color="gray", lw=0.5)
    gauche.set_xlabel("a (vert -> rouge)")
    gauche.set_ylabel("b (bleu -> jaune)")
    gauche.set_title("Palette dans le plan (a,b) - taille = frequence")
    droite.bar(range(K), frequences[ordre], color=couleurs[ordre], edgecolor="k")
    droite.set_xlabel("Couleurs, de la plus frequente a la plus rare")
    droite.set_ylabel("Part des pixels")
    droite.set_title("Frequence des couleurs")
    plt.tight_layout()
    plt.savefig(DOSSIER_PALETTE / "palette.png")


if __name__ == "__main__":
    main()
