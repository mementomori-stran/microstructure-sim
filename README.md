# microstructure-sim

Market microstructure simulator implementing Kyle (1985) and Glosten-Milgrom (1985). Four simulation modes (single, multi-period, Monte Carlo, Markov regime-switching), eleven market-quality metrics with confidence intervals, rule-based written interpretation, and side-by-side model comparison.

## install

```bash
git clone https://github.com/mementomori-stran/microstructure-sim.git
cd microstructure-sim
pip install -r requirements.txt
```

Python 3.10+.

## use

CLI:

```bash
python cli.py run --model kyle --mode single --sigma-v 1.0 --sigma-u 0.5
python cli.py run --model both --mode montecarlo --runs 1000 --periods 50 --compare
python cli.py run --model gm --mode regime --regimes 3 --periods 100
python cli.py run --model both --mode montecarlo --compare --output results/run_01
```

Web UI:

```bash
streamlit run app.py
```

Library:

```python
from microstructure import KyleModel, GlostenMilgromModel, SimulationEngine, Comparator

kyle = KyleModel(sigma_v=1.0, sigma_u=0.5, mu_v=100)
results = SimulationEngine(model=kyle, mode="montecarlo", n_runs=500, n_periods=50, seed=7).run()
print(results.interpretation)

gm = GlostenMilgromModel(v_low=90, v_high=110, pi=0.5, informed_fraction=0.3)
Comparator(kyle, gm, mode="montecarlo", n_runs=500, n_periods=50, seed=7).run().plot()
```

`notebook.ipynb` contains derivations, demonstrations of all modes, and sensitivity heatmaps. Parameter and metric definitions are on the cheat sheet page of the web UI.
