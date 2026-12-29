# Metropolis vs Hamiltonian Monte Carlo for a Lennard-Jones fluid

Comparison of single-particle Metropolis Monte Carlo (MC) and Hamiltonian
Monte Carlo (HMC) for a 3D Lennard-Jones fluid (N = 500, rho = 0.83,
T = 0.71 in reduced units, liquid argon at about 85 K). The methods are
compared by CPU time per independent sample. Course project in computational
physics (SI2530, KTH). Full write-up: [report.pdf](report.pdf).

## Result

With dmax = 0.25 (MC) and dt = 0.014 with 10 steps per trajectory (HMC),
averaged over 10 seeds, HMC needs less CPU time per independent sample:

| Observable                    | MC [ms] | HMC [ms] | Speed-up |
|-------------------------------|---------|----------|----------|
| Potential energy per particle | 89.0    | 43.0     | 2.1x     |
| Pressure                      | 152.7   | 47.9     | 3.2x     |

CPU time per independent sample is $2\tau t_{\text{CPU}}$, where $\tau$ is the
autocorrelation time (ACF summed up to $6\tau$, checked with a binning analysis).
Both methods give the same averages (U/N about -5.746) and the same $g(r)$.
The simulated pressure (about -0.11 in reduced units) differs from the
experimental value; see the report for the discussion.

**Update note:** [report.pdf](report.pdf) was written with an earlier version of the code that computed the minimum image in `forces()` with a division instead of a multiplication by the inverse box length. It gives identical averages but different CPU times (speed-ups 1.8x and 2.6x). The numbers above come from the code in this repository.

## Method

- Truncated Lennard-Jones potential (cutoff 3 $\sigma$), pressure with tail correction
- MC: single-particle Metropolis moves
- HMC: velocity Verlet trajectories with accept/reject on the total energy
- Autocorrelation time from the ACF and from binning analysis

## How to run

Requires a C++17 compiler (g++ or clang++) and Python 3 with numpy, pandas
and matplotlib. The programs read and write files in the current folder, so
run everything from a folder called `results/`:

```
mkdir results
cd results
g++ -std=c++17 -O2 -o lj ../src/lj.cpp
./lj all
python ../analysis/main.py
```

`./lj all` runs every step and takes about 30 min. The steps can also be run
one at a time:

| Command         | What it does                                  |
|-----------------|-----------------------------------------------|
| `./lj tune_mc`  | acceptance rate vs dmax for MC                |
| `./lj tune_hmc` | acceptance rate vs dt for HMC                 |
| `./lj tune_n`   | HMC with different trajectory lengths $n$       |
| `./lj production` | 10 seeds of MC and HMC, and $g(r)$            |

`main.py` needs the output of all four steps. It writes the figures as `.png`
files in `results/`.

## Files

- `src/lj.cpp`: simulation (MC, HMC, $g(r)$ histograms)
- `analysis/main.py`: runs the analysis and makes the figures
- `analysis/plots.py`, `analysis/stats.py`: plotting and autocorrelation analysis
- `report.pdf`: the report

## Future work

- Add Verlet neighbor lists to reduce force evaluation from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$
