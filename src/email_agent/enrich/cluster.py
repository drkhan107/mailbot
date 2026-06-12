"""Greedy online clustering of normalized vectors by cosine similarity.

Pure and deterministic given input order: each item joins the most-similar
existing cluster if similarity >= threshold, else starts a new cluster. Centroids
are running means (renormalized). Good enough for topic bootstrap; swap for a
heavier clusterer later behind the same signature if needed.
"""

from __future__ import annotations

import numpy as np


def cluster_vectors(
    ids: list[str], matrix: np.ndarray, threshold: float = 0.6
) -> tuple[list[list[str]], list[np.ndarray]]:
    clusters: list[dict] = []
    for i in range(len(ids)):
        vec = matrix[i]
        best_idx, best_sim = -1, -2.0
        for c_idx, c in enumerate(clusters):
            sim = float(c["centroid"] @ vec)
            if sim > best_sim:
                best_sim, best_idx = sim, c_idx
        if best_idx >= 0 and best_sim >= threshold:
            c = clusters[best_idx]
            c["members"].append(i)
            members = matrix[c["members"]]
            centroid = members.mean(axis=0)
            norm = np.linalg.norm(centroid)
            c["centroid"] = centroid / norm if norm else centroid
        else:
            clusters.append({"members": [i], "centroid": vec})

    grouped_ids = [[ids[i] for i in c["members"]] for c in clusters]
    centroids = [c["centroid"].astype(np.float32) for c in clusters]
    return grouped_ids, centroids
