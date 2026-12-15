"""
data.py : chargement et préparation des données (tâche d'Abdelali).

Jeu par défaut : Food-101 (101 000 photos, jusqu'à 512 px), toutes les images d'entraînement
(environ 74 000 après mise de côté de la validation), ramenées à 200x200. Le modèle voit
les images 200x200 entières, à l'entraînement comme au test.
Pour aller plus vite (ou si le ViT est trop lourd) : patch=64 donne des morceaux 64x64 pris
au hasard à l'entraînement, et n_train=20000 limite le nombre d'images.

Utilisation dans autoencoder.py / grid.py, à la place du chargement CIFAR-10 actuel :

    from data import get_loaders
    train_loader, val_loader, test_loader = get_loaders()

Pour garder CIFAR-10 (comparaison) :  get_loaders("cifar10", taille=None, patch=None)

Chaque batch est (x, y) comme avec torchvision : `for x, _ in loader` reste valable.
Pixels : float32 dans [0, 1], forme (3, H, W).
"""
import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image


def _charger(nom, split, tf, racine):
    """Télécharge (si besoin) et renvoie le jeu de données. split = 'train' ou 'test'."""
    if nom == "food101":
        return datasets.Food101(racine, split=split, download=True, transform=tf)
    if nom == "cifar10":
        return datasets.CIFAR10(racine, train=(split == "train"), download=True, transform=tf)
    raise ValueError(f"Jeu inconnu : {nom} (choisir 'food101' ou 'cifar10')")


def get_loaders(nom="food101", taille=200, patch=None, n_train=None, n_val=1000, n_test=5000,
                batch_size=32, racine="data", graine=0, workers=None):
    """
    Renvoie (train_loader, val_loader, test_loader).

    taille  : côté des images après préparation (redimensionnement + recadrage centré).
              None = on garde la taille d'origine (utile pour CIFAR-10).
    patch   : côté du morceau pris au hasard à l'entraînement. None = image entière.
    n_train, n_val, n_test : nombre d'images utilisées. n_train=None = toutes les images restantes.
    """
    # Windows : les workers relancent le script principal ; sans "if __name__ == '__main__'" dans
    # le script, ça plante. Par défaut on n'en met donc pas sous Windows (plus lent mais sûr).
    if workers is None:
        workers = 0 if os.name == "nt" else 8
    base = [transforms.Resize(taille), transforms.CenterCrop(taille)] if taille else []
    tf_train = transforms.Compose(
        base + ([transforms.RandomCrop(patch)] if patch else [])
        + [transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    tf_eval = transforms.Compose(base + [transforms.ToTensor()])

    train_aug = _charger(nom, "train", tf_train, racine)     # avec augmentation
    train_eval = _charger(nom, "train", tf_eval, racine)     # mêmes images, sans augmentation
    test_set = _charger(nom, "test", tf_eval, racine)

    # Tirage fixe (graine) : mêmes images à chaque lancement -> résultats reproductibles
    g = torch.Generator().manual_seed(graine)
    ordre = torch.randperm(len(train_aug), generator=g).tolist()
    n_val = min(n_val, len(ordre) // 10)
    val_idx = ordre[:n_val]
    train_idx = ordre[n_val:] if n_train is None else ordre[n_val:n_val + n_train]
    test_idx = torch.randperm(len(test_set), generator=g).tolist()[:n_test]

    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    return (DataLoader(Subset(train_aug, train_idx), batch_size=batch_size, shuffle=True, **kw),
            DataLoader(Subset(train_eval, val_idx), batch_size=max(1, batch_size // 2), **kw),
            DataLoader(Subset(test_set, test_idx), batch_size=max(1, batch_size // 2), **kw))


def verifier(loader, fichier="results/data_apercu.png"):
    """Contrôle rapide : forme, plage des pixels, moyenne par canal, et image d'aperçu."""
    x, _ = next(iter(loader))
    print("forme d'un batch :", tuple(x.shape))
    print("valeurs          : min %.3f | max %.3f" % (x.min(), x.max()))
    print("moyenne RGB      :", [round(v, 3) for v in x.mean(dim=(0, 2, 3)).tolist()])
    os.makedirs(os.path.dirname(fichier), exist_ok=True)
    save_image(x[:16], fichier, nrow=4)
    print("aperçu enregistré :", fichier)


if __name__ == "__main__":
    tr, va, te = get_loaders()
    print(len(tr.dataset), "train |", len(va.dataset), "val |", len(te.dataset), "test")
    print("--- train"); verifier(tr, "results/data_apercu_train.png")
    print("--- test"); verifier(te, "results/data_apercu_test.png")
