import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler


VARIANCE_THRESHOLD = 0.03


CORRELATION_CRITERION = 0.8


TOP_N_FEATURES = 100


def variance_filter(X, feature_names, threshold):
    X_scaled = MinMaxScaler().fit_transform(X)
    keep = VarianceThreshold(threshold=threshold).fit(X_scaled).get_support()
    return X[:, keep], [name for name, kept in zip(feature_names, keep) if kept]


def correlation_filter(X, y, feature_names, criterion):
    n_features = X.shape[1]
    label_corr = np.array([abs(spearmanr(X[:, i], y)[0]) for i in range(n_features)])
    to_drop = set()
    for i in range(n_features):
        if i in to_drop:
            continue
        for j in range(i + 1, n_features):
            if j in to_drop:
                continue
            if abs(spearmanr(X[:, i], X[:, j])[0]) > criterion:
                if label_corr[i] >= label_corr[j]:
                    to_drop.add(j)
                else:
                    to_drop.add(i)
    keep = [i for i in range(n_features) if i not in to_drop]
    return X[:, keep], [feature_names[i] for i in keep]


def top_n_filter(X, y, feature_names, n):
    label_corr = np.array([abs(pearsonr(X[:, i], y)[0]) for i in range(X.shape[1])])
    top = np.argsort(label_corr)[-n:][::-1]
    return X[:, top], [feature_names[i] for i in top]


def select_features(X_train: np.ndarray, y_train: np.ndarray, feature_names: list[str]) -> list[str]:
    X_vt, names_vt = variance_filter(X_train, feature_names, VARIANCE_THRESHOLD)
    X_corr, names_corr = correlation_filter(X_vt, y_train, names_vt, CORRELATION_CRITERION)
    _, names_top = top_n_filter(X_corr, y_train, names_corr, TOP_N_FEATURES)
    selected = set(names_top)
    return [name for name in feature_names if name in selected]


class LabelScaler:
    def __init__(self, y_train: np.ndarray):
        self.mean = float(np.mean(y_train))
        self.std = float(np.std(y_train)) + 1e-8

    def transform(self, y):
        return (y - self.mean) / self.std

    def inverse(self, y):
        return y * self.std + self.mean
