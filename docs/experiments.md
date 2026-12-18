# Experiment settings

The main comparison evaluates USP, GRASP, and CHROMP with GCN and GAT.
All methods use the dataset/backbone configuration in `configs/main_table.json`.
Run the commands below from the repository root directory.

## Data and training

| Dataset | Epochs | Split |
| --- | ---: | --- |
| Cora / CiteSeer | 3,000 | Per-seed random 60/20/20 |
| PubMed | 5,000 | Per-seed random 60/20/20 |
| Computer | 5,000 | Included fixed split |
| Photo | 8,000 | Included fixed split |
| CS | 7,000 | Included fixed split |
| Physics | 8,000 | Included fixed split |
| WikiCS | 2,000 | First provided split; validation and stopping masks combined |
| ogbn-arxiv | 5,000 | Per-seed random 60/20/20 |

We normalize Amazon and Coauthor features and use the original Planetoid
features. Residual connections and model normalization are configured
separately for each dataset and backbone.

The first checkpoint attaining the highest validation accuracy is selected.
Classification accuracy is measured on the corresponding test split. Each run
records its actual split and all epoch measurements. Included fixed split
files are copied into the data directory only when absent; conflicting splits
produce an error.

## Perturbation and grouping

`sigma` is the Gaussian standard deviation. GRASP uses Bernoulli probability
0.7. USP uses independent noise. CHROMP samples one Gaussian vector per group,
with independent draws across groups. Noise is applied to the final-layer
representation during both training and evaluation. At zero noise, all methods
use the common `CLEAN` setting.

The CHROMP configuration in `configs/chroma.json` is shared across datasets,
backbones, seeds, and noise levels:

| Parameter | Value |
| --- | ---: |
| Edge-conflict cap `tau_E` | 0.08 |
| Local conflict cap `tau_Q` | 0.35 |
| Nominal group-size cap `tau_M` | 0.60 |
| Initial scaffold cap | 0.70 |
| Candidate budget | 128 |
| Local score weight | 0.5 |
| Knee risk weight | 0.5 |

Independent-set coloring supplies the initial groups. Oversized groups are
split deterministically. Constrained merging produces a sequence of partitions,
and the structural knee selects a partition from that sequence. The effective
group-size cap is `min(0.95, max(tau_M, initial_max_group_ratio + 0.02))`.
CHROMP builds the partition from the graph topology once and reuses it
across backbones, training seeds, and noise levels.

The eight smaller datasets' final partitions are included. For ogbn-arxiv,
`prepare_groups.py` starts from the included initial partition and completes
merging and selection. `--rebuild-coloring` recomputes its initial coloring.
To reconstruct a partition without replacing a supplied file:

```bash
python prepare_groups.py --dataset cora --output rebuilt_groups
```

Use `--groups rebuilt_groups` when training with that partition. The input
`<dataset>.npy` must be a one-dimensional integer array with one entry per
node in dataset order. Group IDs must run consecutively from zero.

## Main evaluation

The reconstruction score is the rectified cosine similarity of row-centered
released embeddings. Evaluation uses all ordered node pairs, including the
zero diagonal negatives. The eight-dataset evaluation uses the dense score
matrix; ogbn-arxiv uses exact blockwise evaluation with no pair sampling or
score quantization. Large graphs require additional memory for attack evaluation.

Each run stores raw AUC and `AUC_sep = max(AUC, 1 - AUC)`. Aggregation applies
this transformation per seed before averaging. Per-seed files use fractions;
summaries report percentages and sample standard deviations. A cell is
marked complete when all five seeds, 0–4, share one experiment configuration.

Each run stores its configuration in `launch.json` and per-epoch metrics in
`epochs.jsonl`. Use `summarize.py` to aggregate completed runs across seeds.
Keep `protocol_sha256`, `smoke` and `alpha` when exporting runs to CSV for aggregation.

Reference control measurements are in `results/controls_per_seed.csv`.

## Partition runtime and stability

For Table VI, compute the coloring once, time three runs from that coloring,
and rebuild after ten random relabelings of the nodes.

```bash
python prepare_groups.py --dataset cora --output rebuilt_groups --threads 1 --repeats 3 --permutations 10 --save-initial
```

In `rebuilt_groups/cora.json`, `post_coloring_seconds` covers size splitting,
constrained merging and knee selection. The ten permutations each start from
a fresh coloring. The program maps the groups back to the original node order
before computing the adjusted Rand index (ARI). The report includes the mean and minimum ARI,
and the mean and sample standard deviation of the structural contrast `J`.

Use `--groups rebuilt_groups/initial` to train without merging, or
`--groups rebuilt_groups` to train with the selected partition.
For ogbn-arxiv, the supplied initial partition has already been split.
Its timer measures merging and selection.

## Adaptive evaluations

At a fixed noise variance, `--alpha` sets the fraction shared by nodes in a
group. The remaining variance comes from independent noise. Full sharing
is the default. Setting `--alpha 0` runs USP.

```bash
python main.py --dataset cora --method CHROMP --alpha 0.75 --sigma 1.0 --adaptive --device 0
python scripts/make_main_grid.py --adaptive --output runs/adaptive_grid.csv
python scripts/summarize_adaptive.py --input runs --output results/my_adaptive.csv
```

The first command runs one experiment. The second lists the 320 training
commands for Tables VII and S-IV. The last command summarizes completed
runs. A dataset mean covers both backbones and five seeds. The development
set consists of Cora, CiteSeer and Computer. The other five graphs form the
held-out set. A pooled mean appears once all runs in that set are present.

Each run evaluates signed correlation, PCA-whitened correlation and Pair-MLP
on one release. It fits Pair-MLP and chooses score directions on up to 50,000
balanced validation pairs, then reports AUC on up to 100,000 balanced test
pairs. Both endpoints belong to the corresponding node split. For CHROMP,
`known_groups` also reports correlation after subtracting group means when
the evaluator has the partition. The per-run scores are in `adaptive.json`.
