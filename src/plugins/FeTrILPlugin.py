"""FeTrIL (Petit et al., WACV 2023) como plugin do Avalanche.

Ideia do método (exemplar-free):
  1. Etapa 0: o extrator de características é treinado com entropia cruzada, normalmente, e
     depois CONGELADO.
  2. Em toda etapa guarda-se apenas o centróide (média das features) de cada classe.
  3. Etapa t >= 1: nenhum peso do extrator é atualizado. As features reais das classes novas
     são extraídas e, para cada classe antiga p, geram-se pseudo-features por translação
         f_hat(p) = f(n) - mu(n) + mu(p)                                   (Eq. 1 do artigo)
     usando as features de UMA classe nova n (a k-ésima mais similar a p; k=1 no artigo).
  4. Um classificador linear NOVO é treinado sobre [features reais das classes novas +
     pseudo-features das antigas], com L2-normalização das features antes da camada linear.
     No artigo a camada é um LinearSVC (um-contra-todos, C=1, perda hinge ao quadrado, com
     intercepto); a variante FeTrIL_fc usa uma camada totalmente conectada.
"""

import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from avalanche.core import SupervisedPlugin


# ------------------------------------------------------------------------------------------
# captura das features / L2-normalização na entrada da cabeça (sem alterar o modelo)
# ------------------------------------------------------------------------------------------
class _FeatureTap:
    """Pre-hook em ``model.classifier``: captura a entrada (as features do extrator) e, depois
    da etapa 0, aplica a L2-normalização antes da camada linear (inclusive na avaliação).
    """

    def __init__(self, head_module):
        self.capture = False
        self.normalize = False
        self.last = None
        self._handle = head_module.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        x = args[0]
        if self.capture:
            self.last = x.detach()
        if self.normalize:
            x = F.normalize(x, dim=1)
        return (x,) + tuple(args[1:])


# ------------------------------------------------------------------------------------------
# classificadores lineares
# ------------------------------------------------------------------------------------------
def fit_linear_svc_ovr(X, y, n_classes, C=1.0, max_iter=500, history=30):
    """Um-contra-todos com perda hinge ao quadrado, L2 e intercepto regularizado.

    É o mesmo objetivo primal do ``LinearSVC(penalty='l2', loss='squared_hinge', dual=False,
    C=C, fit_intercept=True, intercept_scaling=1)`` do scikit-learn/liblinear (o intercepto é
    uma coluna constante 1 que entra na regularização), resolvido para todas as classes de uma
    vez com L-BFGS (as classes são problemas independentes somados na mesma função).

    X: (N, D) já L2-normalizado; y: (N,) em [0, n_classes). Devolve (W (D, K), b (K,), info).
    """
    N, D = X.shape
    dt = (
        torch.float64
    )  # o objetivo soma N*K termos; float64 evita estagnar a busca em linha
    Xa = torch.cat([X.to(dt), torch.ones(N, 1, dtype=dt, device=X.device)], dim=1)
    S = -torch.ones(N, n_classes, dtype=dt, device=X.device)
    S[torch.arange(N, device=X.device), y] = 1.0
    W = torch.zeros(D + 1, n_classes, dtype=dt, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=max_iter,
        max_eval=int(max_iter * 1.5),
        tolerance_grad=1e-7,
        tolerance_change=1e-12,
        history_size=history,
        line_search_fn="strong_wolfe",
    )
    n_eval = [0]

    def closure():
        opt.zero_grad()
        margin = (1.0 - S * (Xa @ W)).clamp_min(0.0)
        loss = 0.5 * (W**2).sum() + C * (margin**2).sum()
        loss.backward()
        n_eval[0] += 1
        return loss

    opt.step(closure)
    W = W.detach()
    with torch.no_grad():
        margin = (1.0 - S * (Xa @ W)).clamp_min(0.0)
        objective = float(0.5 * (W**2).sum() + C * (margin**2).sum())
    return (
        W[:D].to(X.dtype),
        W[D].to(X.dtype),
        {"solver": "lbfgs_sqhinge_ovr", "evals": n_eval[0], "objective": objective},
    )


def fit_linear_svc_sklearn(X, y, n_classes, C=1.0, tol=1e-4):
    """O classificador do artigo, literalmente (CPU)."""
    from sklearn.svm import LinearSVC

    Xn, yn = X.detach().cpu().double().numpy(), y.cpu().numpy()
    D = Xn.shape[1]
    W = torch.zeros(D, n_classes, dtype=torch.float64)
    b = torch.zeros(n_classes, dtype=torch.float64)
    for k in range(n_classes):
        clf = LinearSVC(
            penalty="l2",
            dual=False,
            tol=tol,
            C=C,
            fit_intercept=True,
            intercept_scaling=1,
        )
        clf.fit(Xn, (yn == k).astype(int))
        W[:, k] = torch.from_numpy(clf.coef_[0])
        b[k] = float(clf.intercept_[0])
    return W.to(X.dtype).to(X.device), b.to(X.dtype).to(X.device), {"solver": "sklearn"}


def fit_linear_fc(
    X, y, n_classes, epochs=50, lr=0.1, patience=10, batch_size=256, seed=0
):
    """FeTrIL_fc: camada totalmente conectada (SGD, lr 0.1, decaimento 0.1 com paciência 10)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    D = X.shape[1]
    lin = torch.nn.Linear(D, n_classes).to(X.device)
    opt = torch.optim.SGD(lin.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.1, patience=patience
    )
    N = len(X)
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g).to(X.device)
        total = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            loss = F.cross_entropy(lin(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step(total / N)
    return (
        lin.weight.detach().t().contiguous(),
        lin.bias.detach(),
        {"solver": "fc_sgd", "final_lr": opt.param_groups[0]["lr"]},
    )


# ------------------------------------------------------------------------------------------
# plugin
# ------------------------------------------------------------------------------------------
class FeTrILPlugin(SupervisedPlugin):
    def __init__(
        self,
        k: int = 1,
        select: str = "sim",  # sim = FeTrIL_k | rand = FeTrIL_rand
        sim: str = "cos",  # cos (artigo) | euclid (código oficial)
        head: str = "svc",  # svc (GPU) | sklearn | fc
        C: float = 1.0,
        max_iter: int = 500,
        fc_epochs: int = 50,
        fc_lr: float = 0.1,
        batch_size: int = 256,
        seed: int = 0,
        verbose: bool = True,
    ):
        super().__init__()
        assert select in ("sim", "rand") and sim in ("cos", "euclid")
        assert head in ("svc", "sklearn", "fc") and k >= 1
        self.k, self.select, self.sim, self.head = int(k), select, sim, head
        self.C, self.max_iter = float(C), int(max_iter)
        self.fc_epochs, self.fc_lr = int(fc_epochs), float(fc_lr)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.verbose = verbose
        self.history = []
        # apenas os centróides das classes já vistas (não é memória de exemplares)
        self.centroids = {}
        self._tap = None
        self._n_done = 0
        self._saved_epochs = None
        self._gen = None

    # -------------------------------------------------------------------------- hooks
    def before_training_exp(self, strategy, *args, **kwargs):
        if self._tap is None:
            self._tap = _FeatureTap(strategy.model.classifier)
            self._gen = torch.Generator(device="cpu").manual_seed(self.seed)
        if self._n_done > 0:  # extrator congelado: o laço de épocas não deve rodar
            self._saved_epochs = strategy.train_epochs
            strategy.train_epochs = 0

    @torch.no_grad()
    def after_training_exp(self, strategy, *args, **kwargs):
        if self._saved_epochs is not None:
            strategy.train_epochs = self._saved_epochs
            self._saved_epochs = None
        model = strategy.model
        if self._n_done == 0:
            self._freeze_extractor(model)
            self._tap.normalize = True  # L2 antes da camada linear, a partir daqui
        self._update(strategy)
        self._n_done += 1

    # -------------------------------------------------------------------------- partes
    @staticmethod
    def _freeze_extractor(model):
        for name, p in model.named_parameters():
            if not name.startswith("classifier"):
                p.requires_grad_(False)

    def _extract(self, strategy):
        model = strategy.model
        was_training = model.training
        model.eval()
        self._tap.capture = True
        ds = strategy.experience.dataset.eval()  # sem data augmentation
        feats, ys = [], []
        try:
            for batch in DataLoader(ds, batch_size=self.batch_size, shuffle=False):
                x = batch[0].to(strategy.device)
                model(x)
                feats.append(self._tap.last.float())
                ys.append(batch[1].to(strategy.device).long())
        finally:
            self._tap.capture = False
            model.train(was_training)
        return torch.cat(feats), torch.cat(ys)

    def _pseudo_features(self, F_new, y_new, new_cls, mu_new):
        """Pseudo-features (Eq. 1) das classes antigas. Devolve (X, y, info)."""
        old_cls = sorted(self.centroids)
        M_old = torch.stack([self.centroids[c] for c in old_cls])  # (P, D)
        M_new = torch.stack([mu_new[c] for c in new_cls])  # (Nn, D)
        if self.sim == "cos":
            score = F.normalize(M_old, dim=1) @ F.normalize(M_new, dim=1).t()
        else:
            score = -torch.cdist(M_old, M_new)
        order = torch.argsort(score, dim=1, descending=True)
        rank = min(self.k, len(new_cls)) - 1

        Xs, ys, chosen_score = [], [], []
        if self.select == "rand":
            mu_of = torch.stack([mu_new[c] for c in new_cls])[
                torch.bucketize(y_new, torch.tensor(new_cls, device=y_new.device))
            ]
            s = int(round(len(F_new) / len(new_cls)))
        for i, p in enumerate(old_cls):
            if self.select == "sim":
                j = int(order[i, rank])
                n = new_cls[j]
                Fn = F_new[y_new == n]
                Xs.append(Fn - mu_new[n] + self.centroids[p])
                chosen_score.append(float(score[i, j]))
            else:
                idx = torch.randperm(len(F_new), generator=self._gen)[:s].to(
                    F_new.device
                )
                Xs.append(F_new[idx] - mu_of[idx] + self.centroids[p])
            ys.append(
                torch.full((len(Xs[-1]),), p, dtype=torch.long, device=F_new.device)
            )
        info = {
            "mean_chosen_score": (
                (sum(chosen_score) / len(chosen_score)) if chosen_score else None
            ),
            "distinct_sources": (
                len({int(order[i, rank]) for i in range(len(old_cls))})
                if self.select == "sim"
                else None
            ),
        }
        return torch.cat(Xs), torch.cat(ys), info

    def _fit_head(self, X, y, n_classes):
        X = F.normalize(X, dim=1)
        if self.head == "svc":
            return fit_linear_svc_ovr(X, y, n_classes, C=self.C, max_iter=self.max_iter)
        if self.head == "sklearn":
            return fit_linear_svc_sklearn(X, y, n_classes, C=self.C)
        return fit_linear_fc(
            X,
            y,
            n_classes,
            epochs=self.fc_epochs,
            lr=self.fc_lr,
            seed=self.seed + self._n_done,
        )

    @torch.no_grad()
    def _update(self, strategy):
        t0 = time.time()
        model = strategy.model
        F_new, y_new = self._extract(strategy)
        new_cls = sorted(torch.unique(y_new).tolist())
        mu_new = {c: F_new[y_new == c].mean(0) for c in new_cls}

        n_real = len(F_new)
        Xs, ys = [F_new], [y_new]
        info = {}
        if self.centroids:
            Xp, yp, info = self._pseudo_features(F_new, y_new, new_cls, mu_new)
            Xs.append(Xp)
            ys.append(yp)
        n_pseudo = sum(len(x) for x in Xs[1:])
        self.centroids.update(mu_new)  # guardados na 1ª vez em que a classe aparece
        X, y = torch.cat(Xs), torch.cat(ys)

        seen = sorted(self.centroids)
        to_idx = {c: i for i, c in enumerate(seen)}
        y_idx = torch.tensor([to_idx[int(c)] for c in y.tolist()], device=y.device)
        with torch.enable_grad():
            W, b, fit_info = self._fit_head(X, y_idx, len(seen))

        lin = model.classifier.classifier  # nn.Linear já ampliado pela adaptação
        ids = torch.tensor(seen, device=lin.weight.device)
        lin.weight.zero_()
        lin.bias.zero_()
        lin.weight[ids] = W.t().to(lin.weight.dtype)
        lin.bias[ids] = b.to(lin.bias.dtype)

        # diagnóstico: acurácia da cabeça nos dados com que foi treinada
        logits = F.normalize(X, dim=1) @ W + b
        pred = logits.argmax(1)
        is_real = torch.zeros(len(X), dtype=torch.bool, device=X.device)
        is_real[:n_real] = True
        acc_real = float((pred[is_real] == y_idx[is_real]).float().mean())
        acc_pseudo = (
            float((pred[~is_real] == y_idx[~is_real]).float().mean())
            if n_pseudo
            else None
        )

        row = {
            "step": int(strategy.experience.current_experience),
            "new_classes": len(new_cls),
            "old_classes": len(seen) - len(new_cls),
            "n_real": n_real,
            "n_pseudo": n_pseudo,
            "head": self.head,
            "head_train_acc_real": acc_real,
            "head_train_acc_pseudo": acc_pseudo,
            "fit_seconds": time.time() - t0,
            "centroid_floats": int(len(self.centroids) * F_new.shape[1]),
            **info,
            **fit_info,
        }
        self.history.append(row)
        if self.verbose:
            ps = "-" if acc_pseudo is None else f"{acc_pseudo * 100:.1f}%"
            print(
                f"[fetril] etapa {row['step']}: {row['new_classes']} novas / "
                f"{row['old_classes']} antigas, {n_real} reais + {n_pseudo} pseudo-features; "
                f"acurácia da cabeça (reais {acc_real * 100:.1f}%, pseudo {ps}); "
                f"{row['fit_seconds']:.1f}s"
            )
