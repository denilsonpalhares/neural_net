# neural_net

Reusable toolkit (`nntools`) plus a web UI (`server`) for time-series neural network projects.

- `nntools/` — generic code: data sources, features, labels, splits, models, training, evaluation. No data inside.
- `server/` — FastAPI app to configure runs and follow training progress.
- `projects/<name>/` — one folder per project: `config.yaml`, `data/`, `runs/`.

## Projects

- `btc_usdt` — predicts whether BTC/USDT goes up or down in the next hour.
  Train 2020–2024, validation 2025, test 2026 (run only on demand).

## Status

Skeleton only; nothing implemented yet.
