# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Built-in scorers: exact match, edit distance, embedding distance. Pure Python."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Optional, Sequence

EDIT_METRICS = ("damerau_levenshtein", "levenshtein", "jaro", "jaro_winkler", "hamming", "indel")
EMBEDDING_METRICS = ("cosine", "euclidean", "manhattan", "chebyshev", "hamming")


def _as_text(value: Any, key: Optional[str] = None) -> str:
    if isinstance(value, dict):
        if key is not None:
            value = value.get(key)
        elif len(value) == 1:
            value = next(iter(value.values()))
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


# ------------------------------------------------------------------ exact match
def exact_match(outputs: dict, expected_outputs: dict) -> dict:
    """Score 1 when outputs equal the reference outputs exactly."""
    return {"key": "exact_match", "score": outputs == expected_outputs}


def exact_match_scorer(
    *, output_key: Optional[str] = None, expected_key: Optional[str] = None, key: str = "exact_match"
) -> Callable[[dict, dict], dict]:
    """Exact match on one field (or the whole dicts when no keys are given)."""

    def scorer(outputs: dict, expected_outputs: dict) -> dict:
        if output_key is None and expected_key is None:
            return {"key": key, "score": outputs == expected_outputs}
        got = (outputs or {}).get(output_key) if output_key else outputs
        want = (expected_outputs or {}).get(expected_key or output_key) if (expected_key or output_key) else expected_outputs
        return {"key": key, "score": got == want}

    scorer.__name__ = key
    return scorer


# ---------------------------------------------------------------- edit distance
def levenshtein(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def damerau_levenshtein(a: Sequence, b: Sequence) -> int:
    """Unrestricted Damerau-Levenshtein distance (adjacent transpositions allowed anywhere)."""
    last_row: dict = {}
    big = len(a) + len(b)
    width = len(b) + 2
    d = [[big] * width for _ in range(len(a) + 2)]
    for i in range(len(a) + 1):
        d[i + 1][0] = big
        d[i + 1][1] = i
    for j in range(len(b) + 1):
        d[0][j + 1] = big
        d[1][j + 1] = j
    for i in range(1, len(a) + 1):
        last_match_col = 0
        for j in range(1, len(b) + 1):
            k = last_row.get(b[j - 1], 0)
            last = last_match_col
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if cost == 0:
                last_match_col = j
            d[i + 1][j + 1] = min(
                d[i][j] + cost,
                d[i + 1][j] + 1,
                d[i][j + 1] + 1,
                d[k][last] + (i - k - 1) + 1 + (j - last - 1),
            )
        last_row[a[i - 1]] = i
    return d[len(a) + 1][len(b) + 1]


def _lcs(a: Sequence, b: Sequence) -> int:
    previous = [0] * (len(b) + 1)
    for ca in a:
        current = [0]
        for j, cb in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if ca == cb else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def indel(a: Sequence, b: Sequence) -> int:
    return len(a) + len(b) - 2 * _lcs(a, b)


def hamming(a: Sequence, b: Sequence) -> int:
    """Mismatched positions, counting the length difference as mismatches."""
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def jaro_similarity(a: Sequence, b: Sequence) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    a_flags = [False] * len(a)
    b_flags = [False] * len(b)
    matches = 0
    for i, ca in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not b_flags[j] and b[j] == ca:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    transpositions = 0
    j = 0
    for i, ca in enumerate(a):
        if a_flags[i]:
            while not b_flags[j]:
                j += 1
            if ca != b[j]:
                transpositions += 1
            j += 1
    t = transpositions / 2
    return (matches / len(a) + matches / len(b) + (matches - t) / matches) / 3


def jaro_winkler_similarity(a: Sequence, b: Sequence, prefix_weight: float = 0.1) -> float:
    sim = jaro_similarity(a, b)
    prefix = 0
    for x, y in zip(a, b):
        if x != y or prefix == 4:
            break
        prefix += 1
    if sim > 0.7:
        sim += prefix * prefix_weight * (1 - sim)
    return sim


class EditDistance:
    """String distance; ``normalize_score=True`` gives 0 (identical) .. 1."""

    def __init__(self, metric: str = "damerau_levenshtein", normalize_score: bool = True) -> None:
        if metric not in EDIT_METRICS:
            raise ValueError(f"Unknown edit distance metric {metric!r}; choose from {EDIT_METRICS}")
        self.metric = metric
        self.normalize_score = normalize_score

    def distance(self, prediction: str, reference: str) -> float:
        a, b = prediction or "", reference or ""
        if self.metric in ("jaro", "jaro_winkler"):
            sim = jaro_similarity(a, b) if self.metric == "jaro" else jaro_winkler_similarity(a, b)
            return 1.0 - sim
        if self.metric == "indel":
            dist, longest = indel(a, b), len(a) + len(b)
        else:
            fn = {"levenshtein": levenshtein, "damerau_levenshtein": damerau_levenshtein, "hamming": hamming}[self.metric]
            dist, longest = fn(a, b), max(len(a), len(b))
        if not self.normalize_score:
            return float(dist)
        return dist / longest if longest else 0.0


def edit_distance_scorer(
    *,
    metric: str = "damerau_levenshtein",
    normalize_score: bool = True,
    output_key: Optional[str] = None,
    expected_key: Optional[str] = None,
    key: str = "edit_distance",
) -> Callable[[dict, dict], dict]:
    """Row scorer: edit distance between the run output and the expected output."""
    measure = EditDistance(metric, normalize_score)

    def scorer(outputs: dict, expected_outputs: dict) -> dict:
        score = measure.distance(_as_text(outputs, output_key), _as_text(expected_outputs, expected_key or output_key))
        return {
            "key": key,
            "score": score,
            "comment": f"Using {metric}, Normalize: {normalize_score}",
            "scorer_info": {"metric": metric, "normalize": normalize_score},
        }

    scorer.__name__ = key
    return scorer


# ----------------------------------------------------------- embedding distance
def _vector_distance(u: Sequence[float], v: Sequence[float], metric: str) -> float:
    if len(u) != len(v):
        raise ValueError(f"Vectors differ in length: {len(u)} vs {len(v)}")
    if metric == "cosine":
        nu = math.sqrt(sum(x * x for x in u))
        nv = math.sqrt(sum(x * x for x in v))
        sim = sum(x * y for x, y in zip(u, v)) / (nu * nv) if nu and nv else 0.0
        if math.isnan(sim) or math.isinf(sim):
            sim = 0.0
        return 1.0 - sim
    if metric == "euclidean":
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))
    if metric == "manhattan":
        return sum(abs(x - y) for x, y in zip(u, v))
    if metric == "chebyshev":
        return max((abs(x - y) for x, y in zip(u, v)), default=0.0)
    if metric == "hamming":
        return sum(x != y for x, y in zip(u, v)) / len(u) if u else 0.0
    raise ValueError(f"Unknown metric {metric!r}; choose from {EMBEDDING_METRICS}")


class EmbeddingDistance:
    """Distance between embeddings from a caller-supplied encoder.

    ``encoder(texts) -> list of vectors``. There is no default encoder: lindeman-trace
    never calls a hosted embedding API. Use a local model or a Bedrock helper.
    """

    def __init__(self, encoder: Callable[[list[str]], Sequence[Sequence[float]]], metric: str = "cosine") -> None:
        if encoder is None or not callable(encoder):
            raise TypeError("EmbeddingDistance requires an encoder callable: encoder(list[str]) -> list[vector]")
        if metric not in EMBEDDING_METRICS:
            raise ValueError(f"Unknown metric {metric!r}; choose from {EMBEDDING_METRICS}")
        self.encoder = encoder
        self.metric = metric

    def distance(self, prediction: str, reference: str) -> float:
        vectors = list(self.encoder([prediction, reference]))
        if len(vectors) != 2:
            raise ValueError("encoder must return one vector per input text")
        return float(_vector_distance([float(x) for x in vectors[0]], [float(x) for x in vectors[1]], self.metric))


def embedding_distance_scorer(
    encoder: Callable[[list[str]], Sequence[Sequence[float]]],
    *,
    metric: str = "cosine",
    output_key: Optional[str] = None,
    expected_key: Optional[str] = None,
    key: str = "embedding_distance",
) -> Callable[[dict, dict], dict]:
    measure = EmbeddingDistance(encoder, metric)

    def scorer(outputs: dict, expected_outputs: dict) -> dict:
        score = measure.distance(_as_text(outputs, output_key), _as_text(expected_outputs, expected_key or output_key))
        return {"key": key, "score": score, "scorer_info": {"encoder": "custom", "metric": metric}}

    scorer.__name__ = key
    return scorer


def bedrock_titan_encoder(bedrock_client: Any, model_id: str = "amazon.titan-embed-text-v2:0") -> Callable[[list[str]], list]:
    """Encoder using a caller-supplied boto3 ``bedrock-runtime`` client (Titan text embeddings)."""

    def encode(texts: list[str]) -> list:
        vectors = []
        for text in texts:
            resp = bedrock_client.invoke_model(
                modelId=model_id, body=json.dumps({"inputText": text}), contentType="application/json", accept="application/json"
            )
            vectors.append(json.loads(resp["body"].read())["embedding"])
        return vectors

    return encode
