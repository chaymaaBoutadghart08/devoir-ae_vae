"""
Devoir maison — Auto-encodeurs et auto-encodeurs variationnels
Master IAA, FSA Ouarzazate — A. Hadri

CODE DE DÉPART, à compléter dans le carnet Google Colab devoir_ae_vae.ipynb.
Complétez les blocs marqués « TODO » ; le reste est fourni.
Ne modifiez pas les noms ni les signatures des fonctions.

Exemples :
    python devoir_ae_vae.py ae   --m 2
    python devoir_ae_vae.py ae   --m 16
    python devoir_ae_vae.py dae  --m 16 --bruit gauss
    python devoir_ae_vae.py dae  --m 16 --bruit masque
    python devoir_ae_vae.py vae  --m 2  --beta 1
    python devoir_ae_vae.py vae  --m 16 --beta 4
    python devoir_ae_vae.py anomalie --m 16 --classe 0
Option --hors-ligne (pip install mlxtend) : sous-ensemble de 5 000 images MNIST,
à n'utiliser que si le téléchargement de MNIST échoue (à signaler dans le rapport).
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = 784  # dimension d'une image MNIST aplatie (28 x 28)


# ---------------------------------------------------------------------------
# Données (fourni)
# ---------------------------------------------------------------------------
def charger_mnist(hors_ligne=False, n_train=None, graine=0):
    """Renvoie (Xtr, ytr, Xte, yte) : images binarisées {0,1} aplaties en 784."""
    if hors_ligne:
        from mlxtend.data import mnist_data          # 5 000 images, 500 par classe
        X, y = mnist_data()
        X = torch.tensor(X / 255.0, dtype=torch.float32)
        y = torch.tensor(y)
        g = torch.Generator().manual_seed(graine)
        perm = torch.randperm(len(X), generator=g)
        X, y = X[perm], y[perm]
        Xtr, ytr, Xte, yte = X[:4000], y[:4000], X[4000:], y[4000:]
    else:
        from torchvision import datasets
        tr = datasets.MNIST("./data", train=True, download=True)
        te = datasets.MNIST("./data", train=False, download=True)
        Xtr = tr.data.float().view(-1, P) / 255.0
        Xte = te.data.float().view(-1, P) / 255.0
        ytr, yte = tr.targets, te.targets
    if n_train is not None:
        Xtr, ytr = Xtr[:n_train], ytr[:n_train]
    # binarisation fixe (seuil 0,5) : la vraisemblance de Bernoulli est alors exacte
    Xtr = (Xtr > 0.5).float()
    Xte = (Xte > 0.5).float()
    return Xtr, ytr, Xte, yte


def afficher_grille(images, chemin, n_col=10, titre=None):
    """Enregistre une grille d'images 28 x 28 (fourni)."""
    images = images.detach().cpu().view(-1, 28, 28).numpy()
    n_lig = math.ceil(len(images) / n_col)
    fig, axes = plt.subplots(n_lig, n_col, figsize=(n_col * 0.9, n_lig * 0.9))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k], cmap="gray_r", vmin=0, vmax=1)
    if titre:
        fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Exercice 6 — Auto-encodeur
# ---------------------------------------------------------------------------
class AE(nn.Module):
    def __init__(self, m=16, h1=512, h2=256):
        super().__init__()
        # TODO (6.1) : encodeur 784 -> h1 -> h2 -> m (ReLU entre les couches)
        #              décodeur m -> h2 -> h1 -> 784, SANS sigmoïde finale (il renvoie des logits)
        self.enc = nn.Sequential(
            nn.Linear(P, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, m)
        )
        self.dec = nn.Sequential(
            nn.Linear(m, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, P)
        )

    def encode(self, x):
        return self.enc(x)

    def decode_logits(self, z):
        return self.dec(z)

    def forward(self, x):
        return torch.sigmoid(self.decode_logits(self.encode(x)))


def corrompre(x, bruit, niveau):
    """Exercice 6.3 : renvoie une version corrompue de x.
    bruit = "gauss"  : ajoute un bruit N(0, niveau^2) puis ramène les valeurs dans [0, 1] ;
    bruit = "masque" : met à 0 une fraction `niveau` des pixels, tirés au hasard.
    """
    if bruit == "gauss":
        return (x + niveau * torch.randn_like(x)).clamp(0.0, 1.0)
    if bruit == "masque":
        masque = (torch.rand_like(x) >= niveau).to(x.dtype)
        return x * masque
    raise ValueError("bruit doit être 'gauss' ou 'masque'")


def entrainer_ae(model, Xtr, epoques, lr=1e-3, bs=128, bruit=None, niveau=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(Xtr), batch_size=bs, shuffle=True)
    for ep in range(epoques):
        tot = 0.0
        for (x,) in loader:
            x_in = corrompre(x, bruit, niveau) if bruit else x
            # TODO (6.2) : logits = sortie du décodeur pour l'entrée x_in ;
            #   perte = entropie croisée binaire entre les logits et l'image PROPRE x,
            #   sommée sur les 784 pixels puis moyennée sur le lot
            #   (indice : F.binary_cross_entropy_with_logits).
            logits = model.decode_logits(model.encode(x_in))
            loss = F.binary_cross_entropy_with_logits(
                logits, x, reduction="sum"
            ) / len(x)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        print(f"  époque {ep + 1:3d}  BCE/image = {tot / len(Xtr):.2f}")
    return model


@torch.no_grad()
def eqm(a, b):
    return ((a - b) ** 2).mean().item()


# ---------------------------------------------------------------------------
# Exercice 7 — VAE
# ---------------------------------------------------------------------------
class VAE(nn.Module):
    def __init__(self, m=16, h1=512, h2=256):
        super().__init__()
        self.m = m
        # TODO (7.1) : corps commun 784 -> h1 -> h2 (ReLU), deux têtes linéaires h2 -> m
        #              (mu et log sigma^2), décodeur identique à celui de l'AE (logits).
        self.corps = nn.Sequential(
            nn.Linear(P, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU()
        )
        self.tete_mu = nn.Linear(h2, m)
        self.tete_logvar = nn.Linear(h2, m)
        self.dec = nn.Sequential(
            nn.Linear(m, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, P)
        )

    def encode(self, x):
        """Renvoie (mu, logvar), chacun de forme (B, m)."""
        h = self.corps(x)
        return self.tete_mu(h), self.tete_logvar(h)

    def reparametrer(self, mu, logvar):
        """Tire z ~ N(mu, diag exp(logvar)) de façon dérivable."""
        # TODO (7.1)
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode_logits(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrer(mu, logvar)
        return self.decode_logits(z), mu, logvar


def perte_vae(x, logits, mu, logvar, beta=1.0):
    """Renvoie (perte, reconstruction, KL), chacun moyenné sur le lot, en nats par image.
    reconstruction = - log p(x | z), sommé sur les pixels ;
    KL = KL(q(z | x) || N(0, I)) en forme close, sommée sur les m coordonnées ;
    perte = reconstruction + beta * KL.
    """
    # TODO (7.2)
    rec = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none"
    ).sum(dim=1).mean()
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    return rec + beta * kl, rec, kl


def entrainer_vae(model, Xtr, Xte, epoques, beta=1.0, lr=1e-3, bs=128):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(Xtr), batch_size=bs, shuffle=True)
    hist = []
    rt, kt = evaluer_vae(model, Xte)
    print(f"  initialisation : test rec {rt:.2f}  KL {kt:.2f}   (test de bon sens : rec ~ 543)")
    for ep in range(epoques):
        model.train()
        R = K = 0.0
        for (x,) in loader:
            logits, mu, logvar = model(x)
            loss, rec, kl = perte_vae(x, logits, mu, logvar, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            R += rec.item() * len(x); K += kl.item() * len(x)
        rt, kt = evaluer_vae(model, Xte)
        hist.append((R / len(Xtr), K / len(Xtr), rt, kt))
        print(f"  époque {ep + 1:3d}  train : rec {hist[-1][0]:.2f}  KL {hist[-1][1]:.2f}"
              f" | test : rec {rt:.2f}  KL {kt:.2f}  -ELBO {rt + kt:.2f}")
    return np.array(hist)


@torch.no_grad()
def evaluer_vae(model, X, bs=500):
    model.eval()
    R = K = 0.0
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        logits, mu, logvar = model(x)
        _, rec, kl = perte_vae(x, logits, mu, logvar)
        R += rec.item() * len(x); K += kl.item() * len(x)
    return R / len(X), K / len(X)


@torch.no_grad()
def borne_iwae(model, X, K=100, bs=100):
    """Exercice 7.5 : moyenne sur X de L_K(x) = E[log (1/K) sum_k w_k]."""
    model.eval()
    tot = 0.0
    for i in range(0, len(X), bs):
        x = X[i:i + bs]
        # TODO (7.5) : pour chaque image du lot,
        #   1. tirer K codes z_k ~ q(z | x)                    -> tenseur (K, B, m)
        #   2. calculer log w_k = log p(x|z_k) + log p(z_k) - log q(z_k|x)   -> (K, B)
        #   3. L(x) = logsumexp_k(log w_k) - log K   (torch.logsumexp : stable numériquement)
        #   puis ajouter la somme des L(x) du lot à `tot`.
        mu, logvar = model.encode(x)                 # (B, m)
        B, m = mu.shape
        eps = torch.randn(K, B, m, device=x.device)
        z = mu.unsqueeze(0) + torch.exp(0.5 * logvar).unsqueeze(0) * eps
        logits = model.decode_logits(z.reshape(K * B, m)).reshape(K, B, P)
        xk = x.unsqueeze(0).expand(K, B, P)
        log_px_z = -F.binary_cross_entropy_with_logits(
            logits, xk, reduction="none"
        ).sum(dim=2)
        log_pz = -0.5 * (z.pow(2) + math.log(2 * math.pi)).sum(dim=2)
        log_qz_x = -0.5 * (
            math.log(2 * math.pi) + logvar.unsqueeze(0)
            + (z - mu.unsqueeze(0)).pow(2) / logvar.exp().unsqueeze(0)
        ).sum(dim=2)
        log_w = log_px_z + log_pz - log_qz_x
        lk = torch.logsumexp(log_w, dim=0) - math.log(K)  # (B,)
        tot += lk.sum().item()
    return tot / len(X)


@torch.no_grad()
def unites_actives(model, X, seuil=1e-2):
    """Exercice 8 : nombre de dimensions u telles que Var_x(E_q[z_u | x]) > seuil."""
    # TODO (8.2) : A_u = variance, sur les images de X, de la moyenne a posteriori mu_u(x).
    #   Renvoyer (nombre de u tels que A_u > seuil, vecteur A).
    model.eval()
    mus = []
    for i in range(0, len(X), 500):
        mu, _ = model.encode(X[i:i + 500])
        mus.append(mu)
    A = torch.cat(mus, dim=0).var(dim=0, unbiased=False)
    return int((A > seuil).sum().item()), A.cpu().numpy()


# ---------------------------------------------------------------------------
# Figures (fourni)
# ---------------------------------------------------------------------------
def nuage_latent(z, y, chemin, titre):
    z = z.detach().numpy(); y = y.numpy()
    fig, ax = plt.subplots(figsize=(6, 5.4))
    sc = ax.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=6, alpha=0.8)
    fig.colorbar(sc, ax=ax, ticks=range(10), label="chiffre")
    ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$"); ax.set_title(titre)
    fig.tight_layout(); fig.savefig(chemin, dpi=150); plt.close(fig)


def courbes(hist, chemin):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot(hist[:, 0], label="train"); axs[0].plot(hist[:, 2], label="test")
    axs[0].set_title("Reconstruction (nats / image)"); axs[0].legend()
    axs[1].plot(hist[:, 1], label="train"); axs[1].plot(hist[:, 3], label="test")
    axs[1].set_title("KL (nats / image)"); axs[1].legend()
    for a in axs:
        a.set_xlabel("époque")
    fig.tight_layout(); fig.savefig(chemin, dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experience", choices=["ae", "dae", "vae", "anomalie"])
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--epoques", type=int, default=20)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--bruit", choices=["gauss", "masque"], default="gauss")
    ap.add_argument("--niveau", type=float, default=None)
    ap.add_argument("--classe", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--hors-ligne", action="store_true")
    ap.add_argument("--sortie", default="resultats")
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.graine); np.random.seed(a.graine)
    os.makedirs(a.sortie, exist_ok=True)
    Xtr, ytr, Xte, yte = charger_mnist(a.hors_ligne, a.n_train, a.graine)
    print(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}")
    tag = f"{a.experience}_m{a.m}"
    res = {"experience": a.experience, "m": a.m}

    if a.experience == "ae":
        model = entrainer_ae(AE(a.m), Xtr, a.epoques)
        with torch.no_grad():
            Xhat = model(Xte)
        res["eqm_ae"] = eqm(Xhat, Xte)
        from sklearn.decomposition import PCA
        pca = PCA(a.m).fit(Xtr.numpy())
        Xp = pca.inverse_transform(pca.transform(Xte.numpy()))
        res["eqm_acp"] = float(((Xp - Xte.numpy()) ** 2).mean())
        afficher_grille(torch.cat([Xte[:10], Xhat[:10], torch.tensor(Xp[:10]).clamp(0, 1).float()]),
                        f"{a.sortie}/{tag}_reconstructions.png", titre="original / AE / ACP")
        if a.m == 2:
            with torch.no_grad():
                nuage_latent(model.encode(Xte), yte, f"{a.sortie}/{tag}_latent.png", "AE, m = 2")

    elif a.experience == "dae":
        niveau = a.niveau if a.niveau is not None else 0.5
        model = entrainer_ae(AE(a.m), Xtr, a.epoques, bruit=a.bruit, niveau=niveau)
        torch.manual_seed(123)
        Xn = corrompre(Xte, a.bruit, niveau)
        with torch.no_grad():
            Xd = model(Xn)
        res.update(bruit=a.bruit, niveau=niveau, eqm_bruite=eqm(Xn, Xte), eqm_debruite=eqm(Xd, Xte))
        afficher_grille(torch.cat([Xte[:10], Xn[:10], Xd[:10]]),
                        f"{a.sortie}/{tag}_{a.bruit}.png", titre="propre / corrompu / débruité")

    elif a.experience == "vae":
        tag += f"_b{a.beta:g}"
        model = VAE(a.m)
        hist = entrainer_vae(model, Xtr, Xte, a.epoques, beta=a.beta)
        courbes(hist, f"{a.sortie}/{tag}_courbes.png")
        rt, kt = evaluer_vae(model, Xte)
        res.update(beta=a.beta, rec=rt, kl=kt, moins_elbo=rt + kt)
        torch.manual_seed(1)
        n_iw = min(1000, len(Xte))
        for K in (1, 10, 100):
            res[f"L{K}"] = borne_iwae(model, Xte[:n_iw], K=K)
        res["unites_actives"] = unites_actives(model, Xte)[0]
        with torch.no_grad():
            afficher_grille(torch.sigmoid(model.decode_logits(torch.randn(64, a.m))),
                            f"{a.sortie}/{tag}_echantillons.png", n_col=8)
            mu, _ = model.encode(Xte[:10])
            afficher_grille(torch.cat([Xte[:10], torch.sigmoid(model.decode_logits(mu))]),
                            f"{a.sortie}/{tag}_reconstructions.png")
            # interpolation entre deux chiffres différents
            ia = int((yte == 1).nonzero()[0]); ib = int((yte == 7).nonzero()[0])
            za, _ = model.encode(Xte[ia:ia + 1]); zb, _ = model.encode(Xte[ib:ib + 1])
            t = torch.linspace(0, 1, 10)[:, None]
            afficher_grille(torch.sigmoid(model.decode_logits((1 - t) * za + t * zb)),
                            f"{a.sortie}/{tag}_interpolation.png")
            if a.m == 2:
                nuage_latent(model.encode(Xte)[0], yte, f"{a.sortie}/{tag}_latent.png", "VAE, m = 2")
                from scipy.stats import norm
                g = torch.tensor(norm.ppf(np.linspace(0.05, 0.95, 15)), dtype=torch.float32)
                zz = torch.stack(torch.meshgrid(g, g.flip(0), indexing="xy"), -1).view(-1, 2)
                afficher_grille(torch.sigmoid(model.decode_logits(zz)),
                                f"{a.sortie}/{tag}_variete.png", n_col=15)

    elif a.experience == "anomalie":
        tag += f"_c{a.classe}"
        model = entrainer_ae(AE(a.m), Xtr[ytr != a.classe], a.epoques)
        # TODO (bonus B1) : s = score d'anomalie de chaque image de test
        #   (erreur quadratique moyenne de reconstruction), tableau numpy de taille len(Xte).
        with torch.no_grad():
            Xhat = model(Xte)
            s = ((Xhat - Xte) ** 2).mean(dim=1).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        res.update(classe=a.classe, auc=float(roc_auc_score((yte == a.classe).numpy(), s)))

    print(json.dumps(res, indent=1))
    with open(f"{a.sortie}/{tag}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
