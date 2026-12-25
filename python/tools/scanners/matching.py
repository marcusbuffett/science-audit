import numpy as np


def ratio_matches(query, train, ratio=0.75):
    distance = query @ train.T
    distance *= -2
    distance += np.einsum("ij,ij->i", train, train)
    distance += np.einsum("ij,ij->i", query, query)[:, None]
    rows = np.arange(len(query))
    nearest = distance.argmin(axis=1)
    first = np.sqrt(distance[rows, nearest]).astype(float)
    distance[rows, nearest] = np.inf
    second = np.sqrt(distance.min(axis=1)).astype(float)
    good = np.flatnonzero(first < ratio * second)
    return good, nearest[good]
