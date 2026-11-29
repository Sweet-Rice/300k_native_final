"""Dataset builder: turn a flat corpus of firmware images into labeled training windows.

Input ``--corpus DIR`` (``<stem>.bin`` + ``<stem>.ranges.json``); output ``OUT/{train,seen}/``
shards, ``OUT/encodings.npz`` and ``OUT/dataset.json`` (parameters, splits, quotas, coverage).
Every scrambled window gets its own fresh encoding; the identity lane (L0) is written as is.

Modules: cli (arguments, main), plan (index, hold-outs, tasks), budget (window quotas),
fresh (fresh encodings, window sampling), tasks (worker jobs), build (pool and shards),
document (dataset.json), segment and memory (staying under --memory-limit-gb).
"""
