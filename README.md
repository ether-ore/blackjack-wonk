# Blackjack Wonk

A research-grade blackjack simulation framework. It has two components:

- **Configurator (Python)** builds a validated JSON *manifest* from a set of
  rule choices (decks, S17/H17, DAS, surrender, penetration, counting system,
  betting spread, play policy, PRNG seed) and transpiles betting policies to
  a small bytecode the simulator runs.
- **Simulator (TypeScript)** executes a manifest and emits a JSON results file
  with detailed telemetry.

Data flow: `rules -> configurator -> manifest.json -> simulator -> results.json`.

The simulator has no hardcoded strategy. Everything it does is specified by the
manifest, so every run is reproducible from the manifest plus its seed.

## Requirements

- Node.js 18+ and npm
- Python 3.10+
- Python packages: `pip install -r requirements.txt` (jsonschema, pytest)

## Build the simulator

```bash
cd src/typescript/simulator_lite
npm install
npm run build
```

## Generate a manifest

Use `configurator_s` for programmatic generation:

```bash
PYTHONPATH=src/python python3 -m configurator.configurator_s \
  --decks 6 \
  --double_on_any_two \
  --double_after_split \
  --surrender_allowed \
  --dealer_peek_mode A_or_T \
  --penetration_pct 75 \
  --counting_key hilo \
  --spread_key hilo_1_to_12 \
  --play_strategy_basis simple_composite \
  --total-players 1 --player-seat 1 \
  --seed 12345 \
  --force
```

The manifest is written under `data/manifests/generated/`.

## Run a simulation

```bash
cd src/typescript/simulator_lite
node dist/index.js \
  --manifest ../../../data/manifests/generated/manifest_*.json \
  --rounds 1000000 \
  --out ../../../data/results/my_run.json
```

Without `--out` the results JSON is printed to stdout. Add `--workers N` to run
N parallel worker processes for large simulations.

## Run the tests

```bash
PYTHONPATH=src/python python3 -m pytest tests/python/unit/
```

## Repository layout

```
data/rules/                 rule definitions (counting systems, spreads,
                            play policies, deviation/index packs, compat matrix)
src/python/configurator/    manifest generation, schemas, betting-VM transpiler
src/python/simulator_support/  standard-deviation validation helper
src/typescript/simulator_lite/ the simulation engine and betting VM
tests/                      Python + TypeScript tests and fixtures
```

## License

Source-available under the **PolyForm Noncommercial License 1.0.0** (see
[`LICENSE`](LICENSE)). Free for noncommercial use (research, personal study,
education, and the other purposes the license enumerates). Commercial use
requires a separate license from the project owner; to request one, open an
issue on this repository. See [`NOTICE`](NOTICE) for details.
