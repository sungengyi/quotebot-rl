"""Linear Thompson-sampling contextual bandit over (chat context, quote) pairs."""
import os
import re

import numpy as np

D = 384                      # all-MiniLM-L6-v2 embedding size
DIM = 2 * D + 2              # ctx*quote block, quote block, cosine, bias
SCALE = D ** 0.5             # makes the ctx*quote block norm ~1

_model = None


def embed(texts):
    """Unit-norm sentence embeddings, shape (n, D), float32."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return np.asarray(
        _model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True),
        dtype=np.float32,
    )


def features(c, Q):
    """c: (D,) context embedding, Q: (n, D) quote embeddings -> (n, DIM)."""
    n = Q.shape[0]
    return np.hstack([
        (c[None, :] * Q) * SCALE,
        Q,
        (Q @ c)[:, None],
        np.ones((n, 1), dtype=np.float32),
    ])


POS = re.compile(
    r"good one|real good|\blol\b|\blmao\b|\blmfao\b|ha(ha)+|😂|🤣|\bfunny\b|\bbased\b|\bperfect\b",
    re.I,
)
NEG = re.compile(r"bad one|\bcringe\b|not funny|\bmid\b|\bboring\b", re.I)


def text_reward(s):
    """+1 / -1 / 0 from a chat message reacting to a quote."""
    if NEG.search(s):
        return -1.0
    if POS.search(s):
        return 1.0
    return 0.0


class Bandit:
    def __init__(self, path="bandit.npz", lam=1.0, v=0.3, prior_cos=0.5):
        self.path = path
        self.v = v
        if os.path.exists(path):
            z = np.load(path)
            self.A, self.b, self.n = z["A"], z["b"], int(z["n"])
        else:
            self.A = lam * np.eye(DIM)
            self.b = np.zeros(DIM)
            self.b[2 * D] = prior_cos     # mild prior: prefer quotes similar to the context
            self.n = 0

    def choose(self, c, Q, exclude=()):
        """Thompson sample. Returns (index, feature row of the chosen quote)."""
        Phi = features(c, Q).astype(np.float64)
        mu = np.linalg.solve(self.A, self.b)
        L = np.linalg.cholesky(self.A)
        theta = mu + self.v * np.linalg.solve(L.T, np.random.randn(DIM))  # cov = A^-1
        scores = Phi @ theta
        if len(exclude) < len(scores):
            scores[list(exclude)] = -np.inf
        i = int(np.argmax(scores))
        return i, Phi[i]

    def update(self, x, r):
        x = np.asarray(x, dtype=np.float64)
        self.A += np.outer(x, x)
        self.b += r * x
        self.n += 1

    def save(self):
        tmp = self.path + ".tmp.npz"
        np.savez(tmp, A=self.A, b=self.b, n=self.n)
        os.replace(tmp, self.path)
