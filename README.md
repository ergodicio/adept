# ADEPT

[![Docs](https://github.com/ergodicio/adept/actions/workflows/docs.yaml/badge.svg)](https://ergodicio.github.io/adept/)
[![Tests](https://github.com/ergodicio/adept/actions/workflows/cpu-tests.yaml/badge.svg)](https://github.com/ergodicio/adept/actions/workflows/cpu-tests.yaml)

![ADEPT](./docs/source/adept-logo.png)

ADEPT is an **A**utomatic **D**ifferentiation **E**nabled **P**lasma **T**ransport code.

The solvers are written in [JAX](https://github.com/jax-ml/jax) and time-integrated with
[diffrax](https://github.com/patrick-kidger/diffrax), so every simulation is differentiable end-to-end and runs on
CPU or GPU. ADEPT can track runs in [Ergodic Tracker](https://tracker.ergodic.io) and [MLflow](https://mlflow.org/).

## Solvers

| `solver:` key | Description | Docs |
| --- | --- | --- |
| `vlasov-1d` | 1D1V Vlasov-Poisson/Maxwell with Fokker-Planck collisions (`vlasov-1d-iaw` adds kinetic ions with Boltzmann electrons) | [overview](docs/source/solvers/vlasov1d/overview.md) · [config](docs/source/solvers/vlasov1d/config.md) |
| `vlasov-1d2v` | 1D2V in cylindrical velocity space, with a full-geometry Coulomb collision operator | [overview](docs/source/solvers/vlasov1d2v/overview.md) · [config](docs/source/solvers/vlasov1d2v/config.md) |
| `vlasov-2d` | 2D2V Vlasov-Maxwell | [overview](docs/source/solvers/vlasov2d/overview.md) · [config](docs/source/solvers/vlasov2d/config.md) |
| `vfp-1d` | Vlasov-Fokker-Planck electron transport (spherical harmonic expansion) | [overview](docs/source/solvers/vfp1d/overview.md) · [config](docs/source/solvers/vfp1d/config.md) |
| `envelope-2d` | 2D laser-plasma envelope solver (TPD, SRS) | [overview](docs/source/solvers/lpse2d/overview.md) · [config](docs/source/solvers/lpse2d/config.md) |
| `lpse-2d` | JAX port of C++ LPSE: TPD or SRS separately, or combined TPD + SRS; independent of `envelope-2d` | [overview](docs/source/solvers/lpse2d_cpp/overview.md) · [config](docs/source/solvers/lpse2d_cpp/config.md) |
| `spectrax-1d` | 1D Hermite-Fourier Vlasov-Maxwell (`hermite-epw-1d` and `hermite-maxwell-1d` are reduced entry points) | [config](docs/source/solvers/spectrax1d/config.md) |
| `hermite-legendre-1d` | 1D1V mixed Hermite-Legendre electrostatic Vlasov-Poisson | [config](docs/source/solvers/hermite_legendre_1d/config.md) |
| `pic-1d` | 1D electrostatic particle-in-cell | — |
| `tf-1d` | 1D warm two-fluid with kinetic closures | [overview](docs/source/solvers/tf1d/overview.md) · [config](docs/source/solvers/tf1d/config.md) |

Example configs for each live in [`configs/`](configs).

## Installation

ADEPT uses [uv](https://docs.astral.sh/uv/). Install it first:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### As a dependency

```bash
uv add "adept[mlflow] @ git+https://github.com/ergodicio/adept.git"
```

or, into an existing environment:

```bash
uv pip install "adept[mlflow] @ git+https://github.com/ergodicio/adept.git"
```

### For development

```bash
git clone https://github.com/ergodicio/adept.git
cd adept
uv sync --extra dev
uv run pre-commit install
```

`uv sync` creates `.venv/` and installs from `uv.lock`, so you get the exact versions CI uses. Python 3.11+ is
required. Prefix commands with `uv run` and you never need to activate the environment.

Use `uv sync --no-default-groups` when running the host-side tracking interfaces with a custom tracker and artifact sink. Install `adept[mlflow]` for legacy MLflow-backed Python workflows.

For an NVIDIA GPU, sync the `gpu` extra instead, which pulls `jax[cuda12]`:

```bash
uv sync --extra gpu
```

## Usage

```bash
uv run run.py --cfg configs/vlasov-1d/epw
```

Give `--cfg` the path without the `.yaml` extension. New runs use [Ergodic Tracker](https://tracker.ergodic.io)
when `ERGODIC_TRACKER_TOKEN_FILE` is set. The file must contain your workspace bearer token and be readable only by
its owner (`chmod 600`). The hosted run ID is printed when the run starts. ADEPT uses the experiment and run names
from the config's `mlflow` section for both backends.

Use the Tracker SDK from the following revision with the ADEPT environment. Set `ERGODIC_TRACKER_TOKEN_FILE` to
the path of your credential file before running the simulation.

```bash
git clone https://github.com/ergodicio/ergodic-tracker.git
git -C ergodic-tracker checkout --detach 0ec0251dcc9dea487cce9f7cefd0c1fd8c20db9b
PYTHONPATH="$PWD/ergodic-tracker/python${PYTHONPATH:+:$PYTHONPATH}" \
  uv run run.py --cfg configs/vlasov-1d/epw
```

Without `ERGODIC_TRACKER_TOKEN_FILE`, new runs use MLflow. Select MLflow explicitly with `--tracking mlflow`
or `tracking: mlflow` at the top level of your YAML. The command-line flag takes precedence over the YAML.
`MLFLOW_TRACKING_URI` points MLflow at an existing server. If the URI is unset, MLflow stores runs locally and
`uv run mlflow ui` opens them at <http://localhost:5000>.

Historical runs remain on their original MLflow server. Use that server's `MLFLOW_TRACKING_URI` and
`uv run run.py --run_id RUN_ID` to reuse a run's saved config and resume under the same ID. Checkpointed WarpX
runs continue through the WarpX `--cfg` workflow using MLflow. The hosted rollout covers fresh `run.py` simulations.

There are other ways to use ADEPT, notably as part of a neural network training pipeline that leverages
differentiable simulation. In reference [1], neural networks are trained to learn forcing functions that drive the
system towards previously unseen behavior. In reference [2], neural networks are trained to help bridge the
micro-macro physics gap in multiphysics simulations.

## Tests

```bash
uv run pytest
```

Long-running parameter sweeps are marked `slow` and skipped by default; run them with `uv run pytest -m slow`.

## Docs

https://ergodicio.github.io/adept/

## Examples

https://github.com/ergodicio/adept-notebooks

## Contributing guide

The contributing guide is in development but for now, just make an issue / pull request and we can go from there :)

Linting and formatting are handled by `ruff` via pre-commit. If you have run `uv run pre-commit install`, it runs on
every commit; otherwise, run it manually before pushing:

```bash
uv run pre-commit run --all-files
```

If you change dependencies in `pyproject.toml`, refresh the lockfile with `uv lock` and commit it — CI installs with
`--frozen`.

## Citation

If you are using this package for your research, please cite the following

```
A. Joglekar and A. Thomas, “ADEPT - automatic differentiation enabled plasma transport,”
ICML - SynS & ML Workshop (https://syns-ml.github.io/2023/contributions/), 2023

```

## References

[1] A. S. Joglekar & A. G. R. Thomas. "Unsupervised discovery of nonlinear plasma physics using differentiable kinetic simulations." J. Plasma Phys. 88, 905880608 (2022).

[2] A. S. Joglekar and A. G. R. Thomas, “Machine learning of hidden variables in multiscale fluid simulation,” Mach. Learn.: Sci. Technol., vol. 4, no. 3, p. 035049, Sep. 2023, doi: 10.1088/2632-2153/acf81a.
