import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


class LinearCd:
    """Least-squares Cd = a + sum(c_i x_i), with the usual OLS prediction interval."""

    def __init__(self, columns):
        self.columns = columns

    def _design(self, X):
        x = X[self.columns].to_numpy(dtype=float)
        return np.column_stack([np.ones(len(x)), x])

    def fit(self, X, y):
        A = self._design(X)
        self.coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ self.coef
        self.dof = len(y) - A.shape[1]
        self.s = np.sqrt(resid @ resid / self.dof)
        self.cov = np.linalg.inv(A.T @ A)
        return self

    def predict(self, X, alpha=0.05):
        A = self._design(X)
        mean = A @ self.coef
        se = self.s * np.sqrt(1 + np.einsum("ij,jk,ik->i", A, self.cov, A))
        t = stats.t.ppf(1 - alpha / 2, self.dof)
        return mean, mean - t * se, mean + t * se


class GaussianProcessCd:
    def __init__(self, features, restarts=2):
        self.features = features
        self.restarts = restarts

    def fit(self, X, y):
        n_feat = len(self.features)
        kernel = (ConstantKernel(1.0, (1e-3, 1e2))
                  * RBF(length_scale=np.ones(n_feat), length_scale_bounds=(1e-2, 1e3))
                  + WhiteKernel(1e-1, (1e-6, 1e1)))
        # standardise both sides so the zero-mean prior and the kernel bounds make sense
        self.y_mean = y.mean()
        self.y_std = y.std()
        self.scaler = StandardScaler().fit(X[self.features])
        self.gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=self.restarts, random_state=0)
        self.gp.fit(self.scaler.transform(X[self.features]), (y - self.y_mean) / self.y_std)
        return self

    def predict(self, X, alpha=0.05):
        # WhiteKernel is part of kernel_, so this std already includes the measurement noise
        z = stats.norm.ppf(1 - alpha / 2)
        mean, std = self.gp.predict(self.scaler.transform(X[self.features]), return_std=True)
        mean = mean * self.y_std + self.y_mean
        std = std * self.y_std
        return mean, mean - z * std, mean + z * std


def boosting_model():
    # a few hundred points, so shallow trees and a slow learning rate
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=10, random_state=0)


class BoostingCd:
    """Gradient boosting with CV+ intervals (Barber et al. 2021)."""

    def __init__(self, features, n_folds=10):
        self.features = features
        self.n_folds = n_folds

    def fit(self, X, y):
        Xf = X[self.features].to_numpy()
        self.fold_models = []
        self.resid = np.empty(len(y))
        self.fold_of = np.empty(len(y), dtype=int)
        folds = KFold(min(self.n_folds, len(y)), shuffle=True, random_state=0).split(Xf)
        for i, (tr, te) in enumerate(folds):
            m = boosting_model().fit(Xf[tr], y[tr])
            self.resid[te] = np.abs(y[te] - m.predict(Xf[te]))
            self.fold_of[te] = i
            self.fold_models.append(m)
        self.full = boosting_model().fit(Xf, y)
        return self

    def predict(self, X, alpha=0.05):
        Xf = X[self.features].to_numpy()
        # every training point votes with its own fold model +- its held-out residual
        fold_preds = np.stack([m.predict(Xf) for m in self.fold_models])
        mu = fold_preds[self.fold_of]
        r = self.resid[:, None]
        n = len(self.resid)
        k_lo = int(np.floor(alpha * (n + 1)))
        k_hi = int(np.ceil((1 - alpha) * (n + 1)))
        lo = np.sort(mu - r, axis=0)[max(k_lo - 1, 0)]
        hi = np.sort(mu + r, axis=0)[min(k_hi - 1, n - 1)]
        return self.full.predict(Xf), lo, hi
