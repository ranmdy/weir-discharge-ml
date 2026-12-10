import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

class LinearCd:
    """Cd = a + c * H/P refit to the data, the Rehbock / Kindsvater-Carter shape."""

    def __init__(self, column="H_over_P"):
        self.column = column

    def fit(self, X, y):
        x = X[[self.column]].to_numpy()
        self.model = LinearRegression().fit(x, y)
        resid = y - self.model.predict(x)
        n = len(y)
        self.dof = n - 2
        self.s = np.sqrt(resid @ resid / self.dof)
        self.x_mean = x.mean()
        self.sxx = ((x - self.x_mean) ** 2).sum()
        self.n = n
        return self

    def predict(self, X, alpha=0.05):
        x = X[[self.column]].to_numpy()
        mean = self.model.predict(x)
        # ordinary prediction interval for a straight-line fit
        t = stats.t.ppf(1 - alpha / 2, self.dof)
        se = self.s * np.sqrt(1 + 1 / self.n + (x[:, 0] - self.x_mean) ** 2 / self.sxx)
        return mean, mean - t * se, mean + t * se


class GaussianProcessCd:
    def __init__(self, features):
        self.features = features

    def fit(self, X, y):
        n_feat = len(self.features)
        kernel = (ConstantKernel(1.0, (1e-3, 1e2))
                  * RBF(length_scale=np.ones(n_feat), length_scale_bounds=(1e-2, 1e3))
                  + WhiteKernel(1e-2, (1e-6, 1e0)))
        # GP on the deviation from the mean Cd, scaled, so the prior mean of zero is sensible
        self.y_mean = y.mean()
        self.y_std = y.std()
        self.scaler = StandardScaler().fit(X[self.features])
        self.gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=0)
        self.gp.fit(self.scaler.transform(X[self.features]), (y - self.y_mean) / self.y_std)
        return self

    def predict(self, X, alpha=0.05):
        z = stats.norm.ppf(1 - alpha / 2)
        mean, std = self.gp.predict(self.scaler.transform(X[self.features]), return_std=True)
        mean = mean * self.y_std + self.y_mean
        std = std * self.y_std
        return mean, mean - z * std, mean + z * std


def boosting_model():
    # small data, so keep the trees shallow and the learning rate low
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=5, random_state=0)


class BoostingCd:
    """Gradient boosting with CV+ intervals (Barber et al. 2021)."""

    def __init__(self, features, n_folds=10):
        self.features = features
        self.n_folds = n_folds

    def fit(self, X, y):
        Xf = X[self.features].to_numpy()
        k = min(self.n_folds, len(y))
        self.fold_models = []
        self.loo_resid = np.empty(len(y))
        self.fold_of = np.empty(len(y), dtype=int)
        for i, (tr, te) in enumerate(KFold(k, shuffle=True, random_state=0).split(Xf)):
            m = boosting_model().fit(Xf[tr], y[tr])
            self.loo_resid[te] = np.abs(y[te] - m.predict(Xf[te]))
            self.fold_of[te] = i
            self.fold_models.append(m)
        self.full = boosting_model().fit(Xf, y)
        return self

    def predict(self, X, alpha=0.05):
        Xf = X[self.features].to_numpy()
        # each training point contributes its own fold model's prediction +- its held-out residual
        fold_preds = np.stack([m.predict(Xf) for m in self.fold_models])
        mu = fold_preds[self.fold_of]
        r = self.loo_resid[:, None]
        n = len(self.loo_resid)
        lo = np.quantile(mu - r, np.floor(alpha * (n + 1)) / n, axis=0, method="lower")
        hi = np.quantile(mu + r, min(np.ceil((1 - alpha) * (n + 1)) / n, 1.0), axis=0, method="higher")
        return self.full.predict(Xf), lo, hi
