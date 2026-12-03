"""Telecharge le dataset Oxford 102 Flowers (8 189 photos, environ 330 Mo) dans Flowers/.

    (pour ne pas avoir à uploader celui assez fastidieux distribué en cours).
"""
import tarfile
import urllib.request

from tqdm import tqdm

from Dataset import DOSSIER_FLEURS, DOSSIER_PROJET

URL = "https://thor.robots.ox.ac.uk/flowers/102/102flowers.tgz"
NOMBRE_IMAGES = 8189


def main():
    if len(list(DOSSIER_FLEURS.glob("*.jpg"))) == NOMBRE_IMAGES:
        print("Dataset deja present dans", DOSSIER_FLEURS)
        return

    archive = DOSSIER_PROJET / "102flowers.tgz"
    with tqdm(unit="o", unit_scale=True, desc="Telechargement") as barre:
        def progression(blocs, taille_bloc, total):
            barre.total = total
            barre.update(blocs * taille_bloc - barre.n)
        urllib.request.urlretrieve(URL, archive, reporthook=progression)

    print("Extraction...")
    with tarfile.open(archive) as tgz:
        tgz.extractall(DOSSIER_PROJET, filter="data")
    (DOSSIER_PROJET / "jpg").rename(DOSSIER_FLEURS)
    archive.unlink()

    nombre = len(list(DOSSIER_FLEURS.glob("*.jpg")))
    assert nombre == NOMBRE_IMAGES, f"{nombre} images trouvees au lieu de {NOMBRE_IMAGES}"
    print(nombre, "images dans", DOSSIER_FLEURS)


if __name__ == "__main__":
    main()
