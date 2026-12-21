<h1 align="center">Does a JEPA Predictor Collapse to the Mean?<br>Toy Experiments with EMA, Frozen and SIGReg Targets</h1>

<p align="center">
  Yeyeong Lee<br>
  VGILab, Seoul National University<br>
  Undergraduate research project · Nov 2026
</p>

<p align="center">
  <img src="results/figures/exp06_shell_game.png" width="100%" alt="Shell game: encoder distance, tracking accuracy and predicted latents">
</p>

<p align="center"><i>Shell game (Exp 06). A ball sits under one of three cups and every action swaps two cups. Without
SIGReg the three cup embeddings merge into one point (a, λ = 0) and tracking falls to chance (b). With λ = 100 the
embeddings stay apart and the predictor, fed only actions, keeps the ball for 32 steps although it was trained on 8;
its predictions stay on the three cups instead of drifting to their mean (c).</i></p>

**TL;DR** A worry about JEPA is that the predictor learns to output the average target and stops tracking anything. We
test this in small synthetic settings and separate three things that are easy to conflate: the predictor outputting
the mean, the target encoder collapsing, and information being lost. We find no pathological mean collapse. The
predictor outputs the mean only when the context carries no information about the target, where the mean is the MSE
optimum (Exp 01–02). Target variance can shrink under EMA by 43% while a linear probe still recovers the input with
R² ≈ 1 (Exp 03–04). With a nonlinear but deterministic target, every run beats the mean baseline by more than 99.9%
(Exp 05). In the shell game, collapse happens in the encoder when SIGReg is off, not in the predictor (Exp 06).

## Setup

```bash
git clone https://github.com/twoye0/jepa-mean-collapse && cd jepa-mean-collapse
pip install torch numpy matplotlib
```

## Run

```bash
python experiments/exp01_mean_prediction.py              # direct MLP, the MSE optimum
python experiments/exp02_jepa_collapse.py                # JEPA with frozen / EMA target, ρ ∈ {0, 0.5, 1}
python experiments/exp03_collapse_dynamics.py            # target variance over training
python experiments/exp04_representation_probe.py         # linear probe before / after
python experiments/exp05_nontrivial_mean_prediction.py   # Y = X² − 1, three seeds
python experiments/exp06_shell_game.py                   # LeJEPA + SIGReg, λ ∈ {0, 1, 10, 100}
```

Everything runs on a CPU. Exp 06 trains four models for 3,000 steps each and writes
`results/figures/exp06_shell_game.png`.

## Results

Exp 01–05 use X, ε ~ N(0, 1) and Y = ρX + √(1−ρ²) ε with ρ ∈ {0, 0.5, 1}. The toy JEPA has a context encoder, a target
encoder that is frozen or updated by EMA (τ = 0.99), and a predictor trained with MSE in embedding space.

| Exp | Question | Result |
| --- | --- | --- |
| 01 | When is a constant output optimal? | Direct MLP at ρ = 0: prediction variance 0.004, MSE 1.027 vs mean baseline 1.022. At ρ = 1 the MSE is 0. |
| 02 | Same in a toy JEPA? | At ρ = 0 predictions are near constant (variance 4.5e-5 to 9.1e-5) while the target embeddings are not (≈ 0.05). At ρ = 0.5 and 1 the predictor beats the mean baseline. |
| 03 | Does EMA shrink the target? | Depends on ρ. Final / initial variance under EMA: 0.57 at ρ = 0, 1.03 at ρ = 0.5, 6.84 at ρ = 1. Frozen stays at 1. |
| 04 | Does shrinking lose information? | No, by a linear probe: at ρ = 0 with EMA the probe MSE goes 2.1e-5 → 3e-6, R² = 0.999997. |
| 05 | Is the mean a default even when Y is predictable? | No. Y = X² − 1: direct MLP MSE ≤ 3e-4 vs ≈ 2 for the mean; toy JEPA ≥ 99.9% better than its own mean baseline in all six runs. |
| 06 | Shell game, multi-step rollout | λ = 0: cup embeddings at distance 0.000, accuracy 0.33. λ = 1 and 10: also collapse. λ = 100: distance 1.93, accuracy 1.00 at k = 1, 8 and 32. |

<details>
<summary><b>More details</b></summary>

- **Exp 02–04 tables.**

  | ρ | Target | Target var. | Pred. var. | Pred. MSE | Mean MSE | Var. ratio (Exp 03) | Probe R² (Exp 04) |
  | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 0.0 | Frozen | 0.048764 | 0.000091 | 0.048899 | 0.048793 | 1.000 | 0.999978 |
  | 0.0 | EMA | 0.052579 | 0.000045 | 0.052647 | 0.052584 | 0.570 | 0.999997 |
  | 0.5 | Frozen | 0.034749 | 0.007633 | 0.027428 | 0.034750 | 1.000 | 0.999979 |
  | 0.5 | EMA | 0.011904 | 0.002403 | 0.009386 | 0.011910 | 1.027 | 0.999993 |
  | 1.0 | Frozen | 0.038663 | 0.038648 | 0.000007 | 0.038666 | 1.000 | 0.999979 |
  | 1.0 | EMA | 0.589432 | 0.589505 | 0.000010 | 0.589680 | 6.844 | 0.999998 |

- **Why variance is not information.** Scaling an embedding by 0.5 cuts its variance to a quarter and loses nothing.
  Exp 04 therefore measures linear recoverability directly. A linear probe only sees linearly decodable information,
  and here it was already near perfect at initialisation, so this is an easy test.
- **Exp 05 baselines** use the evaluation-set mean. JEPA losses live in embedding space, so their absolute MSEs are
  not comparable with the direct MLP or across target modes.
- **Exp 06 setup.** Encoder 3 → 64 → 64 → 2, predictor (2 + 3) → 64 → 64 → 2, loss
  L = (1/K) Σ‖ẑ_k − f(x_k)‖² + λ·SIGReg over all z in the batch, gradient through the target. SIGReg compares the
  empirical characteristic function of 128 random 1D projections with that of N(0, 1).
- **Scope.** One-dimensional or three-state synthetic data, no masking, no images. A limited negative result, not a
  proof that JEPA cannot collapse.

</details>

## Repository

```
experiments/   exp01–exp06, one script per experiment
results/       exp06_shell_game.pt and figures/
```

The Exp 02–04 scripts are the original 2026-11-01 versions. Rerun on CPU they give the same picture; values with
ρ < 1 differ from the tables in the third decimal (e.g. EMA variance ratio 0.566 vs 0.570 at ρ = 0).

The follow-up question, whether a JEPA can track a hidden state over time, is in
[jepa-state-tracking](https://github.com/twoye0/jepa-state-tracking).
