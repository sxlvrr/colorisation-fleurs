"""Application graphique : choisir une image, la voir colorisee, l'enregistrer.

    python Code/application.py

Tkinter est fourni avec Python (Windows, macOS, Linux) : aucune installation en plus,
sauf sous certaines distributions Linux (voir le README).
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from coloriser import POIDS_PAR_DEFAUT, coloriser, ouvrir, vers_image
from Dataset import DOSSIER_RESULTATS
from Modele import charger_modele, choisir_device

APERCU = 360  # taille maximale d'affichage de chaque image, en pixels
TYPES_IMAGES = [("Images", "*.jpg *.jpeg *.png *.bmp *.gif *.tif *.tiff *.webp"), ("Tous les fichiers", "*.*")]


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Colorisation de fleurs")
        self.resizable(False, False)
        self.device = choisir_device()
        # Chaque modele entraine est un dossier de Resultats/ contenant unet.pth
        self.poids = {chemin.parent.name: chemin for chemin in sorted(DOSSIER_RESULTATS.glob("*/unet.pth"))}
        self.modele = None
        self.chemin = None
        self.resultat = None

        barre = ttk.Frame(self, padding=8)
        barre.pack(fill="x")
        ttk.Button(barre, text="Ouvrir une image...", command=self.choisir_image).pack(side="left")
        ttk.Label(barre, text="   Modèle :").pack(side="left")
        self.choix_modele = ttk.Combobox(barre, values=list(self.poids), state="readonly", width=22)
        self.choix_modele.pack(side="left")
        self.choix_modele.bind("<<ComboboxSelected>>", lambda _: self.changer_modele())
        self.bouton_enregistrer = ttk.Button(barre, text="Enregistrer...", command=self.enregistrer,
                                             state="disabled")
        self.bouton_enregistrer.pack(side="right")

        cadre_images = ttk.Frame(self, padding=8)
        cadre_images.pack()
        self.vide = ImageTk.PhotoImage(Image.new("RGB", (APERCU, APERCU), "#e8e8e8"))
        self.panneaux = []
        for colonne, titre in enumerate(["Originale", "Entrée du modèle (noir et blanc)", "Colorisée"]):
            ttk.Label(cadre_images, text=titre).grid(row=0, column=colonne, pady=(0, 4))
            panneau = ttk.Label(cadre_images, image=self.vide)
            panneau.grid(row=1, column=colonne, padx=4)
            self.panneaux.append(panneau)

        self.statut = ttk.Label(self, padding=8)
        self.statut.pack(fill="x")

        if not self.poids:
            self.statut.config(text=f"Aucun modèle trouvé dans {DOSSIER_RESULTATS} : lancez d'abord train.py.")
            return
        defaut = POIDS_PAR_DEFAUT.parent.name
        self.choix_modele.set(defaut if defaut in self.poids else next(iter(self.poids)))
        self.changer_modele()

    def occupe(self, message):
        self.statut.config(text=message)
        self.config(cursor="watch")
        self.update()

    def changer_modele(self):
        nom = self.choix_modele.get()
        self.occupe(f"Chargement du modèle {nom}...")
        try:
            self.modele = charger_modele(self.poids[nom], self.device)
        except Exception as erreur:  # fichier abime ou d'une autre architecture
            self.modele = None
            messagebox.showerror("Modèle illisible", f"{self.poids[nom]}\n\n{erreur}")
            self.statut.config(text="Choisissez un autre modèle.")
        else:
            self.statut.config(text=f"Modèle {nom} prêt. Ouvrez une image (une fleur, de préférence).")
            if self.chemin:
                self.afficher_colorisation()
        finally:
            self.config(cursor="")

    def choisir_image(self):
        chemin = filedialog.askopenfilename(title="Choisir une image", filetypes=TYPES_IMAGES)
        if chemin:
            self.chemin = Path(chemin)
            self.afficher_colorisation()

    def afficher_colorisation(self):
        if self.modele is None:
            return
        self.occupe(f"Colorisation de {self.chemin.name}...")
        try:
            originale = ouvrir(self.chemin)
            gris, couleur = coloriser(originale, self.modele, self.device)
        except Exception as erreur:  # fichier qui n'est pas une image, image abimee...
            messagebox.showerror("Image illisible", f"{self.chemin}\n\n{erreur}")
            self.statut.config(text="Choisissez une autre image.")
            return
        finally:
            self.config(cursor="")

        self.resultat = vers_image(couleur)
        for panneau, image in zip(self.panneaux, [originale, vers_image(gris), self.resultat]):
            self.afficher(panneau, image)
        self.bouton_enregistrer.config(state="normal")
        self.statut.config(text=f"{self.chemin.name} ({originale.width} x {originale.height}) "
                                f"colorisée avec {self.choix_modele.get()}.")

    def afficher(self, panneau, image):
        apercu = image.copy()
        apercu.thumbnail((APERCU, APERCU))
        # Centree sur un fond fixe, pour que la fenetre garde la meme taille
        fond = Image.new("RGB", (APERCU, APERCU), "#e8e8e8")
        fond.paste(apercu, ((APERCU - apercu.width) // 2, (APERCU - apercu.height) // 2))
        panneau.photo = ImageTk.PhotoImage(fond)  # garder une reference, sinon Tkinter efface l'image
        panneau.config(image=panneau.photo)

    def enregistrer(self):
        chemin = filedialog.asksaveasfilename(
            title="Enregistrer l'image colorisée", defaultextension=".png",
            initialdir=self.chemin.parent, initialfile=self.chemin.stem + "_colorisee.png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")])
        if chemin:
            self.resultat.save(chemin)
            self.statut.config(text=f"Enregistrée : {chemin}")


if __name__ == "__main__":
    Application().mainloop()
