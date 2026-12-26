# Stochastic optimal execution

How much extra impact is worth paying to finish a large sale earlier? This C++20 study solves the discrete Almgren–Chriss model, checks the answer by dynamic programming, then compares three schedules on the same simulated price paths. Python provides an independent matrix solution, a stress test and a way to replay user-supplied intraday prices.

**In the synthetic benchmark, trading faster raised expected cost by 2.32 basis points and lowered 95th-percentile shortfall from 121.36 to 97.29 bp versus TWAP.** When volatility was half the forecast, TWAP scored better on the original risk-adjusted objective.

![Inventory over 39 slices and a zoomed view of the cost-risk frontier. The optimized strategy sells earlier than TWAP and moves along the frontier toward lower risk.](results/study.svg)

## Reproduce the experiment

The engine needs a C++20 compiler with floating-point `from_chars` and `jthread`, plus Make. Tests and replay use Python 3.10+ and NumPy. Only the plot requires Matplotlib.

```sh
make
./build/execution --help
./build/execution --paths 100000 --threads 4 --out run

python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make test
make study
```

`make study` regenerates [results](results) with **1,000,000 common price paths**, seed 1729 and four workers. For a different scenario use a separate directory, since each run replaces its output files.

```sh
./build/execution --steps 78 --shares 250000 --lambda 6e-7 --out run/faster
python3 scripts/stress.py run/faster
python3 scripts/figure.py run/faster
```

## Results

A synthetic sale of one million shares at a $100 arrival price spans 39 equal intervals over a trading day. A basis point (bp) is $10,000 on this $100 million order. Shortfall is arrival value minus sale proceeds, so higher values mean worse execution.

| Schedule | Expected cost | Standard deviation | Mean + risk penalty | Simulated mean | Simulated p95 | Mean of worst 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Almgren–Chriss | 11.79 | 51.89 | 19.87 | 11.81 | 97.29 | 119.02 |
| TWAP | 9.47 | 67.95 | 23.33 | 9.50 | 121.36 | 149.88 |
| Forecast VWAP | 10.49 | 65.41 | 23.33 | 10.52 | 118.18 | 145.64 |

All entries are in bp. The first three columns use model moments. The last three come from [the Monte Carlo run](results/costs.csv). The estimated mean difference between Almgren–Chriss and TWAP was +2.312 bp, with a paired standard error of 0.0195 bp. Pairing removes much of the variation from comparing different price histories. The p95 uses the nearest rank, and the last column averages the largest 5% of costs, rounded up to a whole path.

TWAP sells equal slices. Forecast VWAP uses a fixed U-shaped volume profile with weights proportional to $1+8(t-0.5)^2$ at normalized interval midpoints. Both benchmarks and the optimized schedule are fixed before simulation. The optimizer targets **expected cost plus a variance penalty**. The lower p95 is a consequence of that choice.

### When does the result reverse?

[The stress test](results/stress.csv) freezes the original schedule and changes the true temporary impact and volatility. Each cell is the optimized schedule’s objective minus TWAP’s objective in bp. Negative favors the original optimized schedule. The model is deliberately left unfitted to each new scenario.

| Temporary impact | Half volatility | Forecast volatility | Double volatility |
| --- | ---: | ---: | ---: |
| 0.5× | −0.29 | −4.62 | −21.93 |
| 1× | +0.88 | −3.45 | −20.77 |
| 2× | +3.20 | −1.13 | −18.44 |
| 4× | +7.85 | +3.52 | −13.79 |

At baseline impact and half volatility, the avoided risk is too small to justify the extra urgency. At four times the assumed impact and baseline volatility, early trading becomes expensive enough to reverse the ranking again.

## Inside the model

[Almgren and Chriss, *Optimal Execution of Portfolio Transactions*](https://www.risk.net/journal-risk/2161150/optimal-execution-portfolio-transactions) give the linear-impact model. Let $x_k$ be inventory after trade $k$, $x_0=X$, $x_N=0$, $q_k=x_{k-1}-x_k$ and $\tau=1/N$. At each step the sale occurs at the current impacted midpoint less half-spread and temporary impact. Permanent impact and the random price move then affect the next midpoint.

$$
P_k = S_{k-1} - \epsilon - \eta q_k/\tau, \qquad
S_k = S_{k-1} - \gamma q_k + \sigma\sqrt{\tau} Z_k
$$

Here the shocks are independent standard normals. For sell-only schedules, define $a=\eta/\tau-\gamma/2>0$ and $b=\lambda\sigma^2\tau$. Minimizing $E[C]+\lambda\mathrm{Var}(C)$ for dollar shortfall $C$ gives the following moments and solution.

$$
E[C]=\epsilon X+\tfrac12\gamma X^2+a\sum_{k=1}^N q_k^2,
\qquad \mathrm{Var}(C)=\sigma^2\tau\sum_{k=1}^N x_k^2
$$

$$
z=2\operatorname{asinh}\left(\tfrac12\sqrt{b/a}\right),
\qquad x_k=X\frac{\sinh((N-k)z)}{\sinh(Nz)}
$$

[The solver](include/model.hpp) uses scaled exponentials for large arguments and the TWAP limit when $b=0$. It also works backward from mandatory liquidation. With future quadratic cost coefficient $F$, the optimal fraction retained is $a/(a+b+F)$ and the updated value coefficient is $a(b+F)/(a+b+F)$. The final trade has coefficient $a$. The largest difference between both schedules was $2.33\times10^{-10}$ shares in the reference run.

[The simulator](include/simulation.hpp) uses the equivalent shortfall expression $C=E[C]-\sigma\sqrt{\tau}\sum x_k Z_k$ to avoid materializing price paths. Each block of 1,024 paths uses an independent instance of MT19937-64 seeded by the base seed plus block index. Workers write disjoint slices of memory. Final statistics follow path order. Changing worker count preserves results in the same build. Normal transforms can vary across C++ standard libraries.

### Inputs and checks

| CLI flag | Default | Unit or meaning |
| --- | ---: | --- |
| `--steps` | 39 | Equal slices in one trading day |
| `--shares` | 1,000,000 | Initial shares to sell |
| `--spot` | 100 | Arrival price in dollars per share |
| `--sigma` | 1.20 | Dollars per share per square root of a trading day |
| `--spread` | 0.005 | Half-spread and fixed costs in dollars per share |
| `--eta` | 8e-8 | Temporary impact in dollars per share per unit of daily selling rate |
| `--gamma` | 2e-8 | Permanent impact in dollars per share per share sold |
| `--lambda` | 3e-7 | Risk aversion in inverse dollars |
| `--paths`, `--threads`, `--seed` | 100,000 / 4 / 1729 | Default CLI simulation settings |

[Tests](tests/test_execution.py) solve the first-order system independently with NumPy. They also compare direct trade proceeds with the model, check analytic moments and tail estimates, exercise zero risk and extreme urgency, verify the frontier and reject malformed histories.

## Replay historical data

Provide a single instrument’s exchange sessions ordered by date and zero-based step. Each day must have exactly the same number of rows as the chosen study. Use a midpoint observed **at the beginning** of each interval and volume traded over that interval. For example, this two-step fixture is synthetic.

```csv
date,step,mid,volume
2025-01-02,0,100,2000000
2025-01-02,1,99,8000000
2025-01-03,0,100,1000000
2025-01-03,1,101,9000000
```

```sh
# Put the fixture in data/example.csv.
./build/execution --steps 2 --out run/example
python3 scripts/replay.py run/example data/example.csv --lookback 1 --out run/daily.csv
```

[Replay](scripts/replay.py) computes each forecast VWAP schedule from the mean normalized volume profile of prior sessions only. The optimized and TWAP schedules remain fixed. Set impact, volatility and risk tolerance before evaluation. Actual volume is used only for future forecasts. Each day starts at its first midpoint. The script applies modeled execution costs to these observed prices and reports daily shortfall.

All published numbers use synthetic inputs. No live venue, licensed market history or real fills are included. Slices allow fractional shares and assume immediate full execution. The model omits participation limits, queue position, nonlinear impact, drift and intraday changes in volatility. Historical replay cannot recover how a real market would have responded to the hypothetical trades.
