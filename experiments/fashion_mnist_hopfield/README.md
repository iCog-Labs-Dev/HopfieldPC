# Fashion-MNIST Hopfield memory ablation

This experiment compares three predictive-coding architectures on Fashion-MNIST. The graph uses three 64-unit hidden layers and a 10-class softmax cross-entropy head, following the [Storkey Fashion-MNIST demo](../../examples/storkey_hopfield_demo.py). The modern Hopfield architecture runs twice to measure the effect of updating its prototype bank.

## Code map

| File | What it does |
| --- | --- |
| [`pc.py`](pc.py) | Builds the plain PC baseline and provides the graph layout and PC training settings shared by all models. |
| [`ema.py`](ema.py) | Builds the modern Hopfield classifier, initializes its prototypes from training images, and trains with either an EMA-updated bank or a frozen bank. |
| [`storkey.py`](storkey.py) | Replaces the middle layer with a `StorkeyHopfield` node whose learned weights add an attractor term during inference. |
| [`run.py`](run.py) | Loads Fashion-MNIST, trains all arms with paired seeds, evaluates them on clean and noisy images, and writes the comparison. |

Start at `run_trial()` in `run.py` to follow one seed from data loading to test metrics, or at `make_graph()` in each model file to see how its layers are built.

## Comparison arms

| Arm | Middle hidden layer |
| --- | --- |
| `plain` | `Linear` |
| `frozen` | `HopfieldLinear` with a fixed prototype bank |
| `ema` | `HopfieldLinear` with a prototype bank updated after each training batch |
| `storkey` | The demo’s single `StorkeyHopfield` substitution, trained with FabricPC |

The primary contrast is `ema − plain`. The `frozen − plain` contrast measures the effect of adding a fixed bank. The `ema − frozen` contrast measures the effect of the EMA update with the same starting prototypes and retrieval settings. The `ema − storkey` contrast compares the two architectures, including their different predictions and energy functions.

Within each seed, arms share the same balanced train subset, minibatch order, and initialization for matching layers. The frozen and EMA arms start from 64 feedforward middle-layer latents sampled from the training subset without labels. Each model trains on clean examples, then runs iterative inference on all 10,000 test images at each configured noise level. Gaussian noise is applied after normalization and paired across arms. Evaluation uses the final, read-only memory bank with targets free during inference.

## Run

From the repository root, activate a Python environment with the TensorFlow and SciPy extras installed.

```sh
python -m pip install -e '.[tfds,experiments]'

# Smoke test on Fashion-MNIST
python -m experiments.fashion_mnist_hopfield.run \
  --trials 1 --epochs 1 --output-dir outputs/fashion_mnist_hopfield_smoke

# Main run (seeds 0–4, 20 epochs, 500 shots/class, test noise 0 and 2)
python -m experiments.fashion_mnist_hopfield.run \
  --output-dir outputs/fashion_mnist_hopfield
```

Use `--help` for experiment settings. Pass a new output directory for each run. TensorFlow Datasets reuses cached Fashion-MNIST data when available.

The output includes `manifest.json`, one `trial-<seed>.json` per completed paired trial, and `summary.json`. The summary gives mean test accuracy by arm and paired differences in percentage points with unadjusted 95% t intervals across seeds. Each trial includes accuracy and cross-entropy for both conditions plus prototype movement and assignment counts for the modern Hopfield arms.

## Reference run

The default five-seed run completed on CPU with Python 3.12.16 and JAX 0.12.1. These are the mean test accuracies over the five seeds.

| Arm | Clean | Gaussian noise σ = 2 |
| --- | ---: | ---: |
| Plain PC | 82.52% | 49.63% |
| PC + frozen Hopfield | 72.69% | 30.69% |
| PC + EMA Hopfield | 74.87% | 27.56% |
| PC + Storkey | 82.75% | 57.01% |

| Paired contrast | Clean, pp [95% CI] | Gaussian noise σ = 2, pp [95% CI] |
| --- | ---: | ---: |
| EMA − plain | −7.64 [−10.56, −4.73] | −22.08 [−24.33, −19.83] |
| Frozen − plain | −9.83 [−13.22, −6.43] | −18.95 [−22.91, −14.99] |
| EMA − frozen | +2.18 [−1.33, +5.70] | −3.13 [−7.08, +0.82] |
| EMA − Storkey | −7.88 [−10.72, −5.05] | −29.45 [−31.09, −27.82] |

The EMA bank accepted all 1,580 batch updates per seed. Across the five seeds, 43–48 of the 64 slots received assignments. The paired interval for EMA versus frozen memory includes zero in both test conditions. These measurements apply to the fixed settings above.

## Verify

```sh
python -m pytest experiments/fashion_mnist_hopfield/test_experiment.py
```
