# Now or Later: What Planning Success Reveals About a World Model

Code for the paper by Bannuru Mohammed Fawaz. Everything runs on a laptop CPU. All data are simulated, so there is nothing to download.

## Setup

Tested with Python 3.9 on an Apple M2 laptop with 16 GB of memory.

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

Run every command from this folder.

| Paper | Command | Time |
|---|---|---|
| Figure 2, Table 1 and Table 2, grid | `python price_check.py` | 1 min |
| Figure 2, Table 1 and Table 2, random world 1 | `python price_check.py 1` | 1 min |
| Figure 2, Table 1 and Table 2, random world 2 | `python price_check.py 2` | 1 min |
| Table 3; Table 1, four rooms | `python big_check.py` | 8 to 11 min |
| Table 4; Table 1, latent states | `python latent_check.py` | 3 min |
| Figure 1 values and extra checks of the theorems | `python proof_check.py` | 5 s |
| Checks of the theory: 95% noise | `python fog_check.py` | 13 s |
| Checks of the theory: crossroads worlds; Table 5 | `python stress_check.py` | 2 min |
| Checks of the theory: frozen model | `python frozen_check.py` | 2 min |
| Table 6 | `python finite_exam.py` | 26 s |
| Figure 3, grid | `python learned_check.py 5` | 2 min |
| Figure 3, random world 1 | `python learned_check.py 5 1` | 2 min |
| Figure 3, random world 2 | `python learned_check.py 5 2` | 2 min |
| Table 7, grid | `python planner_check.py` | 2 min |
| Table 7, random world 1 | `python planner_check.py 1` | 2 min |
| Table 7, random world 2 | `python planner_check.py 2` | 2 min |
| Table 8, grid | `python gauge_fast.py` | 4 min |
| Table 8, random world 1 | `python gauge_fast.py 1` | 4 min |
| Table 8, random world 2 | `python gauge_fast.py 2` | 4 min |

`price_check.py`, `planner_check.py`, `big_check.py` and `latent_check.py` use up to 6 processes. The last two write `big_check.json` and `latent_check.json` to the current folder. The versions behind the paper's tables are in `results/`, with the printed output of every script.

In Table 8, "Gauge" is the `new, noisy, 10x` line of the output and "Staged" is the `old, noisy` line. `gauge.py` is the staged version and can also be run alone.

The sure-payment test itself is in `price.py`. Its predictions, written before the main runs, and their outcomes are in `price_predictions.md`.

The times are approximate, from single runs on the laptop above.

## Names in the code

| Code | Paper |
|---|---|
| `fog` | uniform noise (Theorem 2) |
| `price loss`, `plan loss` | the two parts of lost reward (Theorem 4), times 1000 |
| `failure` | 1 - success |
| `now/later` | now-or-later tasks |
| `P`, `F` | true world, tested model |
| `rest` | leftover error |
| `smooth`, `mix` | label smoothing, uniform mixing during training |

Shared worlds are in `worlds.py`. `learned_check.py` also holds the tasks and scoring that the larger experiments use.

## Limits

The models are small, and the latent models use one categorical variable, no memory and 10x10 images. Each script states its own limits at the top. `proof_check.py` tests the theorems on examples and does not replace the proofs.

Seeds are fixed, but other versions of NumPy or other hardware may change the last digits.

## License

MIT. See `LICENSE`.
