# Bayesian_Filters — where is the mower?

A robot lawnmower drives around a square lawn. We tell it where to go, but it never does exactly that, and
its sensors are noisy. This repository answers *where is it?* with every classical recursive
Bayesian filter: grid, Kalman, extended Kalman, unscented Kalman and particle filters. All of
them run on **the same simulated world and the same data**, so they can be compared honestly.

| Global localisation with particles | Kidnapped, landmarks not identified: EKF vs PF |
|---|---|
| ![particle filter, global localisation](docs/media/pf_global_localisation.gif) | ![kidnapped mower, EKF vs PF](docs/media/kidnapped_ekf_vs_pf.gif) |

## The book

[`book/main.pdf`](book/main.pdf) is the theory behind the notebooks (chapters 1 to 7 follow notebooks 00 to 06, the
closed-loop notebook 07 goes with chapter 7, and six appendices add background),
with complete derivations and proofs, an *In words* box after each important result, and exercises
with full solutions. It covers the state-space model, the Bayes and grid filters, Gaussian
conditioning and the Kalman filter (information and Joseph forms, Riccati steady state, NEES), the
EKF (linearisation bias, the update as a Gauss–Newton step, data association), the UKF (accuracy of
the unscented transform, the update as statistical linear regression), and the particle filter
(importance sampling, ESS, resampling variance, augmented MCL, mode collapse as genetic drift),
and ends with a comparison of the filters, a closed-loop experiment and the step to smoothing.
The LaTeX sources are in `book/`; `make book` compiles it and `make figures` regenerates its
figures from the `bayesian_filters` package, with the notebooks' random seeds. Every number
that the book quotes from a computation is printed by a notebook or by the figure script and
read into the book (`make figures` writes the figure script's numbers, `make numbers` reads the
notebooks' outputs), so it cannot drift from the code.

[`book/essentials.pdf`](book/essentials.pdf) is a short companion volume: chapter by chapter,
what to retain (definitions, results, methods, the proofs worth knowing, classic examples,
pitfalls and typical exercises), with stars for importance and a few figures, each item pointing
to its page in the book.

## The notebooks

Read them in order. Each one derives its filter, implements it, and tests it on the mower.

| # | Notebook | Run | What you will see |
|---|---|---|---|
| 00 | [The mower's world](notebooks/00_the_mower_world.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/00_the_mower_world.ipynb) | State, unicycle motion model with noisy controls, range–bearing / GPS / compass sensors, "banana" uncertainty, dead-reckoning drift |
| 01 | [The Bayes filter](notebooks/01_bayes_filter.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/01_bayes_filter.ipynb) | Derivation of predict/update; an exact grid filter; a **bimodal** belief (range-only, two landmarks) that settles on the wrong bump before recovering; why grids do not scale |
| 02 | [Kalman filter](notebooks/02_kalman_filter.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/02_kalman_filter.ipynb) | Derivation by Gaussian conditioning; a linear mower (compass + GPS); Riccati convergence of the gain; **NEES** consistency tests with a mis-tuned R |
| 03 | [Extended Kalman filter](notebooks/03_extended_kalman_filter.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/03_extended_kalman_filter.ipynb) | Jacobians (checked by finite differences), angle wrapping, ±2σ checks; where linearisation fails: NEES ≈ 300 after an uncertain start |
| 04 | [Unscented Kalman filter](notebooks/04_unscented_kalman_filter.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/04_unscented_kalman_filter.ipynb) | Sigma points and scaled weights; the same arc, EKF vs UT; the UKF stays consistent where the EKF does not |
| 05 | [Particle filter](notebooks/05_particle_filter.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/05_particle_filter.ipynb) | Importance sampling, weight degeneracy and ESS, systematic vs multinomial resampling, global localisation, sample impoverishment, **multimodal beliefs with unknown data association**, mode collapse, kidnapping and augmented MCL |
| 06 | [Showdown](notebooks/06_showdown.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/06_showdown.ipynb) | All filters on four scenarios, several seeds each, and a scorecard |
| 07 | [Closing the loop](notebooks/07_closing_the_loop.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CL-BZH/Bayesian_Filters/blob/main/notebooks/07_closing_the_loop.ipynb) | The filter **in the loop**: a controller steers the mower along mowing stripes from the filter's estimate; dead reckoning drives it off the lawn, every real filter keeps it on its stripes |

### The short version of notebook 06

| Scenario | EKF | UKF | PF |
|---|---|---|---|
| Tracking, landmarks identified | RMSE 1.16, cheapest | RMSE 1.16, about 1.7× the EKF's time | RMSE 1.22, about 8× the EKF's time |
| Uncertain start | converges, over-confident at first | converges, consistent | needs no guess, converges slower |
| Kidnapped, landmarks identified | recovers in ~66 steps (median) | same as EKF | recovers in ~21 steps (augmented MCL) |
| Kidnapped, landmarks **not** identified | lost in 3 of 8 runs | — | lost in 0 of 8 runs |

*Kidnapped* is the standard robotics name for a robot that is picked up and moved somewhere
else without being told (the *kidnapped robot problem*). The filter is then confidently wrong,
and must first notice it before it can find the mower again.

Use the EKF when the belief is roughly Gaussian, the UKF when the uncertainty is large compared
with the non-linearity, and the particle filter when the belief can be multimodal.

## Quick start

```bash
pip install -r requirements.txt
jupyter lab notebooks/          # the notebooks add the repo root to sys.path themselves
python -m pytest                # 21 tests: Jacobians, unscented transform, filter accuracy and consistency
make book                       # compiles book/main.pdf (needs a TeX Live install with latexmk)
make essentials                 # compiles book/essentials.pdf, the summary volume
```

### Running the notebooks without changing the repository

The notebooks are stored with their outputs, so that GitHub displays them.

- `make notebooks` executes all of them (about 3 minutes) and writes the executed copies to
  `build/notebooks/`, which git ignores; no `__pycache__` is written. The repository is left
  untouched.
- `make notebooks-refresh` re-executes them in place, to update the stored outputs after a change
  to the code. It records no execution timings, so with unchanged code the only differences are
  the few printed run times (ms per step).
- In Jupyter, *Restart Kernel and Run All* reproduces the stored results (every run is seeded).
  To leave the repository clean afterwards, close without saving, or run
  `git restore notebooks/`.

Live demo, drawn with Python's `turtle` graphics module (needs Tk, e.g.
`sudo apt install python3-tk`):

```bash
python -m bayesian_filters.demo --filter pf --global-init --particles 3000
python -m bayesian_filters.demo --filter ekf
python -m bayesian_filters.demo --filter pf --association unknown --recovery --kidnap 300
python -m bayesian_filters.demo --help
```

Keys: `space` pauses, `q` quits.

## The package

```
bayesian_filters/
├── world.py     World (lawn, landmarks, true noise levels), motion & sensor models, simulate()
├── base.py      Filter interface (predict / update / mean / cov) and run_filter()
├── grid.py      GridFilter        histogram Bayes filter on position
├── kf.py        KalmanFilter      generic linear KF;  CompassGpsKF for the mower
├── ekf.py       EKF               known or nearest-neighbour data association
├── ukf.py       UKF               scaled sigma points, augmented control noise, circular means
├── pf.py        ParticleFilter    log-weights, ESS-triggered systematic resampling,
│                                  known/unknown association, augmented MCL, roughening
├── control.py   closing the loop: stripes_path, PathFollower, simulate_closed_loop(), DeadReckoning
├── metrics.py   position RMSE, NEES and chi-square bounds
├── viz.py       matplotlib helpers (one fixed colour per filter)
└── demo.py      live demo (Python turtle graphics)
```

Every filter has the same interface, so comparing them takes three lines:

```python
from bayesian_filters import World, simulate, EKF, ParticleFilter, run_filter, position_rmse
import numpy as np

world = World.default()
run = simulate(world, n_steps=400, seed=1)
for f in [EKF.from_world(world, run.truth[0], np.diag([10, 10, 0.05])),
          ParticleFilter(world, 2000, init="global", seed=0)]:
    print(f.name, position_rmse(run_filter(f, run).means, run.truth, skip=20))
```

`scripts/make_media.py` regenerates the two animations above.

## Further reading

* S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005. Chapters 2–4 and 7–8.
* S. Särkkä, L. Svensson, *Bayesian Filtering and Smoothing*, 2nd ed., Cambridge, 2023.
* S. J. Julier, J. K. Uhlmann, "A new extension of the Kalman filter to nonlinear systems", 1997.
* E. A. Wan, R. van der Merwe, "The unscented Kalman filter for nonlinear estimation", 2000.
* A. Doucet, A. M. Johansen, "A tutorial on particle filtering and smoothing: fifteen years later", 2011.
* Background: [advanced-calculus-for-ml](https://github.com/CL-BZH/advanced-calculus-for-ml), the calculus behind the Jacobians, Taylor expansions, Gauss–Newton steps and densities used here.
* Sequel: [Deep-Kalman-Filters](https://github.com/CL-BZH/Deep-Kalman-Filters), where the models are learned.
* Sequel: [vslam-course](https://github.com/CL-BZH/vslam-course), visual SLAM for the same robot mower: smoothing over a factor graph instead of filtering.

Reference pages (notation, models, pitfalls) are on the
[project wiki](https://github.com/CL-BZH/Bayesian_Filters/wiki).

## Licence

The book (`book/`: text and figures) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you may copy, redistribute and adapt
it for any purpose, with credit. The code, including the notebooks, is under the
[MIT licence](LICENSE). See [`book/LICENSE`](book/LICENSE) and [`LICENSE`](LICENSE).
