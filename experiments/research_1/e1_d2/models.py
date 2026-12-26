"""Fixed multiclass controls on the unmodified 68 E0 features."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from ..legacy.C2.weights import class_balanced_weights

SEED = 42
BETA = .9999


def classifiers(jobs):
    return {
        "DT": DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED),
        "RF": RandomForestClassifier(n_estimators=100, max_features="sqrt",
                                     min_samples_leaf=2, n_jobs=jobs, random_state=SEED),
        "HGB": HistGradientBoostingClassifier(
            learning_rate=.05, max_iter=100, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=5., early_stopping=False, random_state=SEED),
    }


def training_weights(y):
    return class_balanced_weights(np.bincount(y, minlength=6), beta=BETA)
