# models

| File | What it is |
|---|---|
| `cosine200k.pt` | the final model: `runs/cosine200k/model.pt`, 200K steps of cosine on top of Stage B2 (exact-format 0.620) |
| `stage-b2.pt` | `runs/stage-b2/model.pt`, the WSD Stage B run that `cosine200k` starts from |

Both are the original runs' weights, not the repro chain's. Load one with `--init-model` or the eval scripts.
