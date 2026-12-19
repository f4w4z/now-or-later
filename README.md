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
| Checks of the theory: 95% noise | `python fog_check.py` | 13 s |
| Checks of the theory: crossroads worlds; Table 1 | `python stress_check.py` | 2 min |
| Checks of the theory: frozen model | `python frozen_check.py` | 2 min |
| Table 2 | `python finite_exam.py` | 26 s |
| Figure 1, grid | `python learned_check.py 5` | 2 min |
| Figure 1, random world 1 | `python learned_check.py 5 1` | 2 min |
| Figure 1, random world 2 | `python learned_check.py 5 2` | 2 min |
| Table 3 | `python big_check.py` | 11 min |
| Table 4 | `python latent_check.py` | 3 min |
| Table 5, grid | `python gauge_fast.py` | 4 min |
| Table 5, random world 1 | `python gauge_fast.py 1` | 4 min |
| Table 5, random world 2 | `python gauge_fast.py 2` | 4 min |
| Extra numerical checks of the theorems | `python proof_check.py` | 3 s |

`big_check.py` and `latent_check.py` use up to 6 processes. They write `big_check.json` and `latent_check.json` to the current folder. The versions behind the paper's tables are in `results/`, with the printed output of every script.

In Table 5, "Gauge" is the `new, noisy, 10x` line of the output and "Staged" is the `old, noisy` line. `gauge.py` is the staged version and can also be run alone.

The times are from one run on the laptop above, with six of the smaller scripts running at once.

## Names in the code

| Code | Paper |
|---|---|
| `fog` | uniform noise (Theorem 2) |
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
