# SPDX-FileCopyrightText: 2023 German Aerospace Center
# SPDX-License-Identifier: MIT
"""DLR inference core, adapted from flight-phase-lstm commit edad523.

Original: src/pof_functions/{network,weighted_kmeans_optimizer,create_dataset}.py.
Only inference is retained. np.int and pd.value_counts use supported equivalents;
Series-to-scalar conversion is explicit. The network, scaling and optimizer are unchanged.
The upstream license is downloaded with the source in vendor/.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

PHASES = ["taxi", "take-off", "initial climb", "climb", "cruise", "descent", "approach", "landing"]
LIMITS = {"ts": (4, 1800), "alt": (0, 41000), "spd": (0, 470), "roc": (-10000, 10000)}
WEIGHTS = [0.7, 0.8, 0.1]
CLUSTERS = 160


class LSTMTagger(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(7, 16, num_layers=2)
        self.hidden2tag = nn.Linear(16, 8)

    def forward(self, x):
        output, _ = self.lstm(x.reshape(len(x), 1, -1))
        return torch.log_softmax(self.hidden2tag(output.reshape(len(x), -1)), dim=1)


def norm(value, name):
    lower, upper = LIMITS[name]
    return np.clip((value - lower) / (upper - lower), 0, 1)


def kmeans_segmentation(x, n_mu, weights=WEIGHTS, max_iters=100):
    n, dims = x.shape
    c = np.zeros(n, dtype=int)
    same_class, rest = divmod(n, n_mu)
    start = 0
    for i in range(n_mu):
        end = start + same_class + int(i < rest)
        c[start:end] = i
        start = end

    def distance(x1, x2):
        return np.sqrt(sum(weights[i] * (x1[i] - x2[i]) ** 2 for i in range(dims)))

    def means(labels):
        result = np.zeros((n_mu, dims))
        counts = np.zeros(n_mu)
        for i, sample in enumerate(x):
            result[labels[i]] += sample
            counts[labels[i]] += 1
        return result / np.maximum(counts, 1)[:, None]

    mu = means(c)
    for _ in range(max_iters):
        new_c = c.copy()
        counts = pd.Series(new_c).value_counts()
        for idx in range(1, n - 1):
            if counts[c[idx + 1]] < 1800 and counts[c[idx - 1]] < 1800:
                if c[idx + 1] != c[idx] and counts[c[idx]] > 4:
                    if distance(x[idx], mu[c[idx + 1]]) < distance(x[idx], mu[c[idx]]):
                        new_c[idx] = c[idx + 1]
                elif c[idx - 1] != c[idx] and counts[c[idx]] > 4:
                    dist_curr = distance(x[idx], mu[c[idx]])
                    dist_prev = distance(x[idx], mu[c[idx - 1]])
                    if dist_prev < dist_curr:
                        if new_c[idx - 1] == c[idx - 1]:
                            new_c[idx] = c[idx - 1]
                        elif distance(x[idx - 1], mu[c[idx - 1]]) - distance(x[idx - 1], mu[c[idx]]) < dist_curr - dist_prev:
                            new_c[idx] = c[idx - 1]
                            new_c[idx - 1] = c[idx - 1]
        if np.array_equal(new_c, c):
            break
        c = new_c.copy()
        mu = means(c)
    return c


def predict(model, trajectory):
    columns = ("alt", "spd", "roc")
    scaled = np.column_stack([norm(trajectory[name].to_numpy(), name) for name in columns])
    # Short recordings cannot supply 160 non-empty clusters; no synthetic padding is added.
    cluster_count = min(CLUSTERS, len(trajectory))
    clusters = kmeans_segmentation(scaled, cluster_count)
    features = []
    for cluster in range(cluster_count):
        indices = np.flatnonzero(clusters == cluster)
        first, last = indices[0], indices[-1]
        features.append([norm(len(indices), "ts")] + [
            norm(trajectory[name].iloc[index], name)
            for name in columns for index in (first, last)
        ])
    with torch.inference_mode():
        probabilities = model(torch.tensor(features, dtype=torch.float32)).exp().numpy()
    return probabilities[clusters], clusters, cluster_count
