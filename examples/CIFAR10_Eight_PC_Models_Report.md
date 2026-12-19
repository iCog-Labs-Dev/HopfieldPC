# Eight predictive coding models on CIFAR-10

[Experiment notebook](FabricPC_JKUPC_vs_EMAPC_vs_StorkeyPC_vs_VanillaPC_CIFAR10.ipynb)

**Momentum PC achieved the highest mean clean accuracy (46.06%). Fixed PC reached 45.78% and trained about 20 seconds faster per run.** The largest gain came from moving from Vanilla PC to Fixed PC (+2.26 percentage points). Updating the prototypes with momentum added another 0.28 points. Under the strongest Gaussian noise, Hybrid PC led at 34.66%, just 0.03 points ahead of EMA PC.

## Experimental design

Each model trained from scratch for 30 epochs with seeds 0, 1 and 2. Models shared the data order within each seed. Each run used 7,500 batches of 200 images, 20 inference steps at a step size of 0.05, and AdamW with a learning rate of 0.001 and weight decay of 0.1.

The networks mapped 3,072 input values through two sigmoid layers of 256 and 128 units, a third layer of 128 units and a 10-class softmax output. The experiment varied the third layer.

- **Vanilla PC** used a sigmoid linear layer. **Storkey PC** used a Storkey Hopfield layer.
- **Fixed, EMA, Momentum, Kalman and Hybrid PC** shared a HopfieldLinear layer. Fixed kept its initial prototypes. EMA moved assigned prototypes 10% toward their batch means. Momentum tracked velocity, Kalman adjusted updates using uncertainty, and Hybrid combined both mechanisms.
- **JKU PC** trained its prototype table with AdamW by differentiating through one retrieval step.

The six prototype models started from the same 64 × 128 random table within each seed. Evaluation kept the final memory unchanged.

## Clean test performance

Accuracy is the mean ± sample standard deviation across three seeds. Gains are percentage points relative to Vanilla PC. Times are mean training seconds per run.

| Model | Parameters | Clean accuracy | Gain | Seconds |
|---|---:|---:|---:|---:|
| Vanilla PC | 837,386 | 43.52 ± 0.44% | — | 365.1 |
| Storkey PC | 837,259 | 44.29 ± 0.49% | +0.77 | 425.7 |
| Fixed PC | 837,386 | 45.78 ± 0.09% | +2.26 | 396.0 |
| EMA PC | 837,386 | 45.93 ± 0.33% | +2.41 | 416.5 |
| Momentum PC | 837,386 | **46.06 ± 0.13%** | **+2.54** | 416.1 |
| Kalman PC | 837,386 | 46.02 ± 0.42% | +2.50 | 418.7 |
| Hybrid PC | 837,386 | 46.04 ± 0.35% | +2.52 | 420.4 |
| JKU PC | 845,578 | 44.27 ± 0.83% | +0.75 | 398.9 |

Parameter counts exclude external prototype banks. JKU PC includes 8,192 trainable table entries. It had the largest variation across seeds and finished 1.51 points below Fixed PC.

Fixed PC had the smallest observed variation across seeds. Momentum improved on Fixed in all three paired runs, by 0.34, 0.30 and 0.21 points respectively. The 0.04-point spread between Momentum, Hybrid and Kalman is too small to establish a reliable ranking from three seeds.

## Gaussian noise robustness

The notebook added Gaussian noise after input normalization and used the same images and noise draws for all models. Entries are mean test accuracy in percent. The last column measures the loss in percentage points from clean inputs to σ = 1.5.

| Model | σ = 0 | 0.25 | 0.5 | 1.0 | 1.5 | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla PC | 43.52 | 43.07 | 41.63 | 37.68 | 32.91 | 10.61 |
| Storkey PC | 44.29 | 43.72 | 42.25 | 37.70 | 32.85 | 11.44 |
| Fixed PC | 45.78 | 45.26 | 43.69 | 39.40 | 34.22 | 11.56 |
| EMA PC | 45.93 | 45.31 | 43.79 | **39.62** | 34.63 | 11.30 |
| Momentum PC | **46.06** | 45.40 | 43.92 | 39.45 | 34.59 | 11.47 |
| Kalman PC | 46.02 | 45.46 | 44.08 | **39.62** | 34.53 | 11.49 |
| Hybrid PC | 46.04 | **45.59** | **44.10** | 39.56 | **34.66** | 11.38 |
| JKU PC | 44.27 | 43.87 | 42.46 | 38.15 | 33.48 | 10.79 |

**The choice of robustness measure matters.** Hybrid achieved the highest accuracy at three of the four nonzero noise levels. Vanilla lost the fewest points as noise increased, but its accuracy remained below Hybrid at every level. Hybrid’s advantage over Vanilla narrowed from 2.52 points on clean images to 1.75 points at σ = 1.5. The results support higher accuracy on noisy inputs, with no evidence of a smaller absolute decline for Hybrid.

## Training behavior and limitations

Target energy fell sharply during training. For seed 0, Vanilla decreased from 0.7538 to 0.0071 and Momentum from 0.7951 to 0.0078. Vanilla ended with lower target energy yet scored 3.02 points below Momentum on clean images. Total energy includes model-specific terms, so negative values alone do not indicate better classification.

The visible adaptive runs reported 7,500 bank updates and 11–18 prototypes used out of 64. Tracking assignments per prototype across epochs would help determine whether a smaller bank could deliver similar accuracy.

This report uses the supplied notebook summaries. Jupyter temporarily suppressed some progress messages, leaving gaps in the individual logs. The final tables covered all eight models, but the supplied noise results lacked per-seed variation. Additional paired seeds and repeated noise draws would help quantify uncertainty in the small differences between adaptive methods.

## Recommendation

Use **Fixed PC** as the baseline for further memory experiments. It captured about 89% of Momentum’s clean accuracy gain over Vanilla while keeping the prototype table unchanged. Prioritize **Momentum PC** for clean accuracy and **Hybrid PC** for Gaussian noise tests. Compare both against Fixed under matched seeds before attributing a substantial benefit to adaptive updates.
