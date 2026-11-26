"""Vectorised forward algorithm for the step-2 HMMClassifier (same maths as hmmlearn's
score(), computed for all clips at once). Checked against hmmlearn in step 3."""
import numpy as np
from scipy.special import logsumexp


def hmm_loglik_fast(clf, X):
    """X: (N, 30, 144) filled clips -> (N, n_words) log-likelihoods."""
    Z = clf._transform(X)                                    # (N, T, D) after scaler + PCA
    N, T, D = Z.shape
    out = np.empty((N, len(clf.models)))
    for c, m in enumerate(clf.models):
        mu = m.means_                                        # (S, D)
        var = np.diagonal(m.covars_, axis1=1, axis2=2)       # (S, D) diagonal variances
        # emission log-probability of every frame under every state (diagonal Gaussian)
        diff2 = (Z[:, :, None, :] - mu[None, None]) ** 2 / var[None, None]
        logB = -0.5 * (D * np.log(2 * np.pi) + np.log(var).sum(1)[None, None] + diff2.sum(-1))
        with np.errstate(divide="ignore"):
            logA = np.log(m.transmat_)
            log_alpha = np.log(m.startprob_)[None] + logB[:, 0]
        for t in range(1, T):                                # forward recursion
            log_alpha = logsumexp(log_alpha[:, :, None] + logA[None], axis=1) + logB[:, t]
        out[:, c] = logsumexp(log_alpha, axis=1)
    return out
