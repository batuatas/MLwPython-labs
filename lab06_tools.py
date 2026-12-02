"""Tools for Laptop lab 6: Three grapes, no labels.

Machine Learning with Python, University of Amsterdam, Fall 2026.
Laptop labs: Batuhan Atas (b.atas@uva.nl).

The lab notebook downloads this file and runs `from lab06_tools import *`.
You do not need to read it to do the lab. It loads the wines, gives you two
helpers (the silhouette plot and the stability of a clustering), checks your
submission, and keeps the grape of every wine locked until the tutor gives the
password. (Reading it will spoil the surprise.)

The data: the chemical analysis of 178 wines grown in the same region in Italy,
made from three different grape cultivars (the "Wine" data set of the UCI Machine
Learning Repository, Aeberhard and Forina, 1991, licensed CC BY 4.0). It comes
with scikit-learn, so nothing has to be downloaded.
"""

import hashlib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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


FEATURES = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
            "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
            "od280/od315", "proline"]
GRAPES = np.array(["grape A", "grape B", "grape C"])
_PASSWORD_SHA = "8286ee4ea8f54f0276bcd4a125de6fd38a58534eebe24df396f05febeee3a91a"   # filled in by the build script
COLORS = np.array(["#25567B", "#C0002A", "#E0A100", "#2E7D5B", "#7B4F9E", "#3FA7B5", "#8C6D46", "#555555"])

_DATA = {}


def _data():
    if not _DATA:
        from sklearn.datasets import load_wine
        wine = load_wine(as_frame=True)
        X = wine.data.rename(columns={"od280/od315_of_diluted_wines": "od280/od315"})[FEATURES]
        _DATA["X"] = X
        _DATA["grape"] = pd.Series(GRAPES[wine.target], name="grape")
    return _DATA["X"].copy(), _DATA["grape"].copy()


@public
def load_wines():
    """The 178 wines: 13 chemical measurements each. The grape stays locked."""
    return _data()[0]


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


class _Missing(Exception):
    pass


def _ns():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None:
            return ip.user_ns
    except ImportError:
        pass
    import __main__
    return vars(__main__)


def _get(name):
    ns = _ns()
    if name not in ns:
        raise _Missing(f"I cannot find <code>{name}</code>. Did you run your cell above? "
                       f"Use exactly this name.")
    if ns[name] is Ellipsis:
        raise _Missing(f"<code>{name}</code> is still <code>...</code>: replace the dots with "
                       f"your code, then run the cell.")
    return ns[name]


def _check(f):
    """Turn a check into a friendly one: no tracebacks, only feedback."""
    def wrapper(*args, **kwargs):
        try:
            f(*args, **kwargs)
        except _Missing as e:
            _not_yet(str(e))
        except Exception as e:  # anything unexpected in the student's objects
            _not_yet(f"Something in your answer does not work yet "
                     f"(<code>{type(e).__name__}: {e}</code>). Run your cell again and check it.")
    wrapper.__name__ = f.__name__
    wrapper.__doc__ = f.__doc__
    return public(wrapper)


# --------------------------------------------------------------------- setup --

@public
def setup_ok():
    """Print the library versions and say whether the lab is ready."""
    import sklearn
    import scipy
    X = load_wines()
    _ok(f"You are ready. Your data: <b>{len(X)} wines</b>, each with <b>{X.shape[1]} chemical "
        f"measurements</b>. No label: which grape made each wine stays locked.<br>"
        f"<span style='color:#555'>pandas {pd.__version__} · scikit-learn {sklearn.__version__} · "
        f"scipy {scipy.__version__}</span>")


# ------------------------------------------------------------------- helpers --

@public
def silhouette_plot(X_scaled, labels, ax=None):
    """One bar per example: its silhouette, sorted within each cluster (Lecture 12)."""
    from sklearn.metrics import silhouette_samples, silhouette_score
    labels = np.asarray(labels)
    s = silhouette_samples(X_scaled, labels)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    bottom = 0
    for c in np.unique(labels):
        values = np.sort(s[labels == c])
        ax.barh(np.arange(bottom, bottom + len(values)), values, height=1.0,
                color=COLORS[c % len(COLORS)], edgecolor="none")
        ax.text(-0.02, bottom + len(values) / 2, f"cluster {c}", ha="right", va="center", fontsize=9)
        bottom += len(values) + 4
    score = silhouette_score(X_scaled, labels)
    ax.axvline(score, color="black", linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_yticks([])
    ax.set_xlabel("silhouette of a wine")
    ax.set_title(f"silhouette score {score:.2f} (dashed line)")
    ax.set_xlim(min(-0.1, s.min() - 0.05), 1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    return ax


@public
def stability(model, X, draws=30, share=0.8, seed=0):
    """Does the clustering come back? (Lecture 12, "Stability")

    Cluster all rows once. Then, `draws` times: take a random `share` of the rows, cluster
    them again, and compare with the clustering of all rows on those rows (adjusted Rand
    index). Return the mean: about 1 means the same groups come back every time.
    """
    from sklearn.base import clone
    from sklearn.metrics import adjusted_rand_score
    X = pd.DataFrame(X).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    everything = clone(model).fit_predict(X)
    scores = []
    for _ in range(draws):
        rows = rng.choice(len(X), int(share * len(X)), replace=False)
        sample = clone(model).fit_predict(X.iloc[rows])
        scores.append(adjusted_rand_score(everything[rows], sample))
    return float(np.mean(scores))


# ---------------------------------------------------------------- submission --

@_check
def check_submission():
    k = _get("my_k")
    labels = _get("my_labels")
    try:
        k = int(k)
    except (TypeError, ValueError):
        raise _Missing("<code>my_k</code> should be a whole number: the number of clusters you report.")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != 178:
        return _not_yet(f"<code>my_labels</code> should hold one cluster number for each of the 178 wines; "
                        f"yours has shape {labels.shape}. Use the labels of your chosen clustering, "
                        f"for example <code>labels</code> of Step 1.")
    found = sorted(set(labels.tolist()) - {-1})
    noise = int((labels == -1).sum())
    if len(found) != k:
        return _not_yet(f"Your labels contain {len(found)} clusters, but <code>my_k</code> is {k}. "
                        f"Make them match.")
    if not 2 <= k <= 10:
        return _not_yet("Report between 2 and 10 clusters.")
    sizes = pd.Series(labels[labels != -1]).value_counts().sort_index()
    text = ", ".join(f"cluster {c}: {n} wines" for c, n in sizes.items())
    if noise:
        text += f", and {noise} wines as noise"
    _ok(f"Your clustering: <b>{k} clusters</b> ({text}). Now wait until the tutor unlocks the grapes.")


# ---------------------------------------------------------------- the grapes --

@public
def unlock_grapes(password):
    """The grape of every wine: the known answer, kept locked until now."""
    if password is Ellipsis or not isinstance(password, str) or password.strip() in ("", "..."):
        _not_yet("The grapes are still locked. Wait for the password on the screen, and type it in quotes.")
        return None
    if hashlib.sha256(password.strip().lower().encode()).hexdigest() != _PASSWORD_SHA:
        _not_yet("That is not the password. Look again at the screen.")
        return None
    grape = _data()[1]
    counts = grape.value_counts().sort_index()
    _ok("The grapes are unlocked: " + ", ".join(f"{n} wines of {g}" for g, n in counts.items()) + ".")
    return grape


class _Locked(Exception):
    pass


@public
def check_unlocked(grape):
    """Stop a cell while the grapes are still locked."""
    if grape is None:
        raise _Locked("The grapes are still locked. Wait for the password, then unlock them in Task 5.")


@public
def report(labels, grape):
    """Your clusters against the grapes: the contingency table and the adjusted Rand index."""
    from sklearn.metrics import adjusted_rand_score
    if grape is None:
        _not_yet("Unlock the grapes first, with the password on the screen.")
        return None
    labels = np.asarray(labels)
    table = pd.crosstab(np.asarray(grape), labels, rownames=["grape"], colnames=["your cluster"])
    display(table)
    ari = adjusted_rand_score(grape, labels)
    if ari > 0.8:
        verdict = "your clusters are close to the three grapes"
    elif ari > 0.4:
        verdict = "your clusters follow the grapes in part"
    else:
        verdict = "your clusters are not the grapes"
    _box("#25567B", "#EAF1F7",
         f"<b>Adjusted Rand index = {ari:.2f}</b>: {verdict} (1: the same groups; 0: chance).<br>"
         f"Each row is one grape: where did its wines go? Each column is one of your clusters: "
         f"which wines are in it?<br>"
         f"Tell the tutor your number of clusters and your adjusted Rand index.")
    return ari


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
    if type(value).__name__ == "_Locked":
        _not_yet(str(value))
        return None
    if type(value).__name__ == "NotFittedError":
        _not_yet("The model has not learned anything yet. Complete and run the cell with "
                 "<code>fit</code> above first.")
        return None
    if _mentions_ellipsis(value) or _cell_has_dots(shell):
        _not_yet("This cell still contains the dots <code>...</code>. Fill them in, then run the "
                 "cell again. Stuck? Unfold the toolbox at the start of the mission.")
        return None
    return shell.showtraceback((etype, value, tb), tb_offset=tb_offset)


try:
    from IPython import get_ipython as _get_ipython
    if _get_ipython() is not None:
        _get_ipython().set_custom_exc((Exception,), _unfilled_dots_handler)
except ImportError:
    pass
