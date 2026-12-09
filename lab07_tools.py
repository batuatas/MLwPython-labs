"""Tools for Laptop lab 7: Patterns, oddballs and a first network.

Machine Learning with Python, University of Amsterdam, Fall 2026.
Laptop labs: Batuhan Atas (b.atas@uva.nl).

The lab notebook downloads this file and runs `from lab07_tools import *`.
You do not need to read it to do the lab. It loads the tumors and gives you
one helper that counts the weights of a network.

The data: measurements of the cell nuclei in images of 569 breast tumors, with
the diagnosis, malignant or benign (the "Breast Cancer Wisconsin (Diagnostic)"
data set of the UCI Machine Learning Repository, Wolberg, Mangasarian, Street and
Street, 1993, licensed CC BY 4.0). It comes with scikit-learn, so nothing has to
be downloaded. We keep the ten mean measurements of every tumor.
"""

import warnings

import numpy as np
import pandas as pd

try:
    from IPython.display import HTML, display
except ImportError:  # outside Jupyter
    HTML = None

    def display(x):
        print(x)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

__all__ = ["FEATURES"]  # functions are added by @public below


def public(f):
    __all__.append(f.__name__)
    return f


FEATURES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
            "concave_points", "symmetry", "fractal_dimension"]

_DATA = {}


def _data():
    if not _DATA:
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer(as_frame=True)
        X = cancer.data[[f"mean {f.replace('_', ' ')}" for f in FEATURES]]
        X.columns = FEATURES
        _DATA["X"] = X
        _DATA["y"] = pd.Series((cancer.target == 0).astype(int), name="malignant")  # 1 = malignant
    return _DATA["X"].copy(), _DATA["y"].copy()


@public
def load_tumors():
    """The 569 tumors: the ten measurements X, and the diagnosis y (1 = malignant, 0 = benign)."""
    return _data()


# ------------------------------------------------------------------ feedback --

def _box(color, background, text):
    if HTML is None:
        for a, b in [("<b>", ""), ("</b>", ""), ("<code>", "`"), ("</code>", "`"), ("<br>", "\n")]:
            text = text.replace(a, b)
        print(text)
        return
    display(HTML(f'<div style="border-left:5px solid {color};background:{background};color:#1a1a1a;'
                 f'padding:8px 12px;margin:4px 0;font-family:sans-serif;font-size:14px;'
                 f'line-height:1.45">{text}</div>'))


def _ok(text=""):
    _box("#2E7D5B", "#EAF5EE", "&#10003; <b>Well done.</b> " + text)


def _not_yet(text):
    _box("#D98C00", "#FDF4E3", "<b>Not yet.</b> " + text)


# --------------------------------------------------------------------- setup --

@public
def setup_ok():
    """Print the library versions and say whether the lab is ready."""
    import sklearn
    X, y = load_tumors()
    _ok(f"You are ready. Your data: <b>{len(X)} tumors</b>, each with <b>{X.shape[1]} "
        f"measurements</b>, and the diagnosis: <b>{y.sum()} malignant</b>, {len(y) - y.sum()} benign.<br>"
        f"<span style='color:#555'>pandas {pd.__version__} · scikit-learn {sklearn.__version__}</span>")


# ------------------------------------------------------------------- helpers --

@public
def count_weights(model):
    """The number of weights, intercepts included, that a fitted network (or a pipeline ending in one) learned."""
    if hasattr(model, "best_estimator_"):                # a fitted grid search: take its best model
        model = model.best_estimator_
    net = model[-1] if hasattr(model, "steps") else model
    if not hasattr(net, "coefs_"):
        raise ValueError("count_weights needs a fitted MLPClassifier or MLPRegressor (or a pipeline ending in one).")
    return int(sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_))


# ------------------------------------------- friendly message for unfilled dots --

def _mentions_ellipsis(err):
    seen = set()
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if "llipsis" in str(err):
            return True
        err = err.__cause__ or err.__context__
    return False


def _cell_has_dots(shell):
    """Whether the cell that is running still contains the dots ... outside quotes."""
    try:
        src = shell.user_ns["In"][-1]
    except Exception:
        return False
    import re
    src = re.sub(r"#.*", "", src)                       # comments
    src = re.sub(r"(\"[^\"]*\"|'[^']*')", "", src)   # strings such as "..."
    return "..." in src


def _unfilled_dots_handler(shell, etype, value, tb, tb_offset=None):
    if type(value).__name__ == "NotFittedError":
        _not_yet("The model has not learned anything yet. Complete and run the cell with "
                 "<code>fit</code> above first.")
        return None
    if _mentions_ellipsis(value) or _cell_has_dots(shell):
        _not_yet("This cell still contains the dots <code>...</code>. Fill them in, then run the "
                 "cell again. Stuck? Unfold the toolbox at the start of the mission.")
        return None
    if isinstance(value, NameError) and getattr(value, "name", None):
        _not_yet(f"Python does not know <code>{value.name}</code> yet. Check the spelling, or run the "
                 "cell that makes it first: the steps build on each other.")
    return shell.showtraceback((etype, value, tb), tb_offset=tb_offset)


try:
    from IPython import get_ipython as _get_ipython
    if _get_ipython() is not None:
        _get_ipython().set_custom_exc((Exception,), _unfilled_dots_handler)
except ImportError:
    pass
