"""Turn a flat corpus of firmware images into labeled training windows for the ViT encoder.

Input: ``--corpus DIR`` of ``<stem>.bin`` + ``<stem>.ranges.json`` (from scripts/build_corpus.py).
Output: ``OUT/{train,seen}/shard-NNNNN.npz``, ``OUT/encodings.npz`` and ``OUT/dataset.json``
(every parameter, the split assignment, counts, quotas and coverage). Record arrays and label
rules are documented in ``datagen.corpus.windows`` and ``datagen.corpus.labels``.

Planning: the identity lane (L0, real RV32IMC) plus, per pass, one virtual template per
scrambler lane (levels 0-4, plain and randomized) holding every image. Virtual templates are
never scrambled; they key window positions and quotas.

Splits are decided before any window is sampled. Held-out program groups (``--heldout-programs``
FRAC|FILE, linked groups together) and projects (``--heldout-projects``, purposeful tier) get no
windows here (the eval set is built separately); groups sharing a tag with a held-out project are
quarantined; ``--exclude-groups`` drops whole linked components. Other windows go to ``train``,
except a ``--seen-frac`` share drawn per window that goes to ``seen``. Sources found in several
projects are kept in one owner project (``common``/``nolibc`` sources in one group).

Budget (``--target-windows N``): no byte of an (encoding, image) is in two windows. Capacity
is measured once per image on its plain code rows (``sample_disjoint`` unbounded); N is split
tier -> project (``--project-cap``) -> level -> profile -> task (``allocate``). Tier weights and
the project cap are hard limits, level weights soft (see ``level_shares`` in dataset.json).

Fresh encodings: every scrambled window is written in its own new encoding (a seed from its
slot, ``FRESH_SEED_SCHEME``), applied to that window's image alone in memory; the identity lane
is written unchanged. Seeds and language_ids must be new (not held out, not in any
``--disjoint-encodings-from`` dataset); a violation stops the build with exit status 3.
``--verify`` derives every encoding again from its recorded seed, level and image.

Modules: common (formats, errors), cli (arguments, main), plan (index, hold-outs, tasks), budget
(window quotas), sampling (per-image window sampling), fresh (fresh encodings), tasks (worker
jobs), build (the pool and shard writing), document (dataset.json), verify (--verify).
Exit status: see cli.
"""
