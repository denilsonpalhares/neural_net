# neural_net — contexto para continuar o trabalho

## Objetivo (não negociar)
Esta rede **só informa P(sobe/desce) na próxima hora**. Ela não opera e **não deve ser julgada por lucro/backtest com taxas**.
Uma segunda rede (futura) lerá as probabilidades de BTC/USDT, ETH/USDT e BTC/ETH e decidirá operar.
Logo: avaliar por log loss vs constante, AUC, calibração e estabilidade no tempo (walk-forward).
Previsões exportadas para a rede seguinte devem ser **out-of-sample** (walk-forward), nunca de dados em que o modelo treinou.

## Estrutura
- `nntools/` — código genérico (dados, features, labels, splits, modelos, treino, avaliação). Sem dados dentro.
- `server/` — FastAPI para configurar runs e acompanhar o treino.
- `projects/<nome>/` — uma pasta por par: `config.yaml`, `data/`, `runs/`, `evaluations/`. Manter `nntools` genérico para servir vários pares (próximos: ETHUSDT, BTC/ETH).
- `projects/btc_usdt/` — BTCUSDT 1h. Treino 2020–2024, validação 2025, **teste 2026 intocado**.

## Regras
- O bloco de teste (2026) só é usado no fim, uma vez (`--test`, `--include-test`). Não use para escolher modelo.
- Compare novos modelos contra o piso: logístico, AUC ~0,545–0,57, log loss validação ~0,6903 (constante 0,6930). Precisa melhorar log loss/AUC, não só acurácia.

## Resultados medidos (BTCUSDT 1h, 2026-12-07)
- Baseline logístico no último candle: acurácia val ~53,3%, AUC ~0,545.
- CNN 1D (16k params) **não** superou o baseline: early stopping na época 1, overfit a partir da 2.
- O sinal vem de reversão à média na forma do candle (posição do close no range, corpo, stoch) e está encolhendo: corr com o label ~-0,14 (2020) → ~-0,05 (2026).
- Walk-forward logístico 2022–2025: AUC 0,55–0,60 em 2022–2024, 0,535–0,556 em 2025. Retreinar por trimestre não supera um modelo treinado uma vez antes de 2022.
- Horizontes maiores têm menos sinal: 4h AUC ~0,54, 24h ~0,52. 1h é o melhor alvo.
- Com taxas, operar não é viável (taxa de equilíbrio ~1–2,5 bps por lado) — irrelevante para o objetivo.

## Como rodar em máquina nova
Dados brutos, `features.parquet`, `runs/` e `.venv` **não** estão no git. Recrie:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # Python 3.11–3.13; instale torch (CPU ou CUDA) conforme a máquina
python -m nntools.cli download projects/btc_usdt   # candles da Binance
python -m nntools.cli build projects/btc_usdt      # features, labels, splits
```
Outros comandos (`python -m nntools.cli <cmd> <projeto>`): `baseline`, `train [--device cpu|cuda]`, `walkforward`, `export-predictions`, `evolve`.
Servidor: `uvicorn server.app:app`.
Versionados e úteis: `projects/btc_usdt/data/predictions/` (p_up.parquet, metrics.json) e `evaluations/walkforward.json`.

## Próximos passos sugeridos
- Tentar melhorar além do piso logístico (novas features, outros modelos) medindo só na validação/walk-forward.
- Criar projetos ETHUSDT e BTC/ETH reutilizando `nntools`.
- Exportar probabilidades out-of-sample dos três pares para a rede de decisão.
