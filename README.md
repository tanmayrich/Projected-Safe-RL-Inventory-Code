# Projection-Based Safe Reinforcement Learning for Multi-Echelon Inventory Control

## Scope

This compact research archive contains the Python implementation of the three-echelon capacity-constrained inventory system, centralized Beta-policy PPO actor, graph neural network value critic, state-dependent action projection, receiver-side capacity guard, PPO-NoProjection, PPO-Lagrangian, SAC, classical inventory-control policies and experiment configurations. It also contains the available primary numerical evaluation data, training diagnostics, baseline-tuning data and 20 trained checkpoints. Pre-rendered figures, duplicate result exports and earlier auxiliary experiments have been excluded. Public-facing filenames, experiment labels and associated paths have been standardized. Model checkpoints and archived numerical CSV files are preserved byte-for-byte; historical experiment identifiers within the checkpoints are retained as provenance.

## Setup

Python 3.11.9 was used in the original environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

Platform-specific PyTorch installation guidance: https://pytorch.org/get-started/locally/.

## Source layout

| Path | Purpose |
|---|---|
| `inventory_rl/` | Environment, demand, baseline policies, PPO, actor and GNN critic |
| `train.py` | Projected PPO and PPO-NoProjection training |
| `train_ppo_lagrangian.py` | PPO-Lagrangian training |
| `train_sac.py` | SAC training |
| `config_nominal.yaml` | Main physical and computational settings, including final baseline parameters |
| `config_base.yaml` | Base configuration used by the smoke test |
| `generated_configs/training_ppo/` | Projected PPO and PPO-NoProjection configurations (five seeds each) |
| `generated_configs/training_comparators/` | PPO-Lagrangian and SAC configurations (five seeds each) |
| `generated_configs/ood_scenarios/` | Three OOD scenario definitions |
| `evaluate_nominal.py` | Nominal evaluation |
| `evaluate_ood.py` | Frozen-policy OOD evaluation |
| `generate_publication_results.py` | Publication table and figure generation from episode data |
| `outputs/` | Archived checkpoints, numerical evaluation data, training and baseline-tuning diagnostics |

The earlier baseline-tuning source files `tune_ss_baseline.py` and its helper `compare_methods_paired.py` are retained for provenance. They are not the final seven-method evaluation workflow. Their full execution has not been independently verified in this compact package. Use the final baseline parameters in `config_nominal.yaml` for manuscript evaluation.

## Experimental settings

Three controlled echelons; 200 periods per episode; nominal storage capacities [350, 550, 750]; replenishment lead times 2–5 periods; maximum order 300 per echelon; regime-switching demand; service target 0.95. Independent training seeds: 123, 231, 321, 777, 999. Each learning-based method receives 204,800 environment interactions per seed. Nominal evaluation uses 50 common scenarios; each of three OOD conditions uses 20 common scenarios.

## Training (optional)

The supplied checkpoints permit evaluation without retraining. To train from scratch, use a separate working copy to avoid overwriting the archived models. Examples for seed 123:

```bash
python train.py --config generated_configs/training_ppo/projected_ppo_seed_123.yaml
python train.py --config generated_configs/training_ppo/ppo_no_projection_seed_123.yaml
python train_ppo_lagrangian.py --config generated_configs/training_comparators/ppo_lagrangian_seed_123.yaml
python train_sac.py --config generated_configs/training_comparators/sac_seed_123.yaml
```

Repeat for the other four seeds by replacing 123 with the corresponding seed. Only load PyTorch checkpoints from trusted sources.

## Archived evaluation data and regeneration

The principal archived data are:

- `outputs/nominal_evaluation/all_episode_results.csv` (1,150 nominal episodes)
- `outputs/ood_evaluation/all_ood_episode_results.csv` (1,380 OOD episodes)

To regenerate the available corrected publication tables and figures directly from these archived data (no training or reevaluation required):

```bash
python generate_publication_results.py
```

The script writes generated tables and figures to `outputs/publication_results/`. Export filenames and Excel sheet names follow the revised manuscript numbering: Tables 5, 6, 7, 9 and 10, and Appendix Tables C1 and C2. Table 8 is not regenerated (see availability limitations below).

## Fresh evaluation using the supplied trained models

Use a separate copy of the repository. Run the nominal evaluation first, followed by OOD evaluation, then regenerate the publication results:

```bash
python evaluate_nominal.py
python evaluate_ood.py
python generate_publication_results.py
```

The evaluation scripts may reuse per-method/seed CSVs if present. These caches are not included in this compact archive. To repeat the fresh evaluation later, use a new copy or move the generated `per_method_seed/` subdirectories out of the two evaluation directories before running the commands again. Preserve the original archived episode CSVs separately; evaluation overwrites the corresponding aggregate outputs. The OOD evaluation uses nominally trained policies and changes the demand, lead-time or capacity settings as defined in the scenario configuration.

## Additional supporting data

Each trained-policy directory follows `<method>_seed_<seed>/`, where `<method>` is `projected_ppo`, `ppo_no_projection`, `ppo_lagrangian`, or `sac`. The 20 seed-specific YAML configurations use the same experiment identifiers so that new training outputs and evaluation checkpoint paths agree. Historical identifiers inside the original binary checkpoints are not used for locating the renamed files. Keep the archived checkpoints in a separate copy before retraining.

Training metrics and available SAC episode logs are provided alongside the 20 checkpoints. The training convergence summary is in `outputs/nominal_evaluation/training_convergence_diagnostic.csv`. The archived baseline-tuning data are in `outputs/baseline_tuning/`.

## Availability and verification limits

This archive is a selected subset of the original research repository. It does not include pre-rendered plots or duplicate and earlier result exports. The original episode-level records underlying the final execution-layer ablation (revised Table 8 and Figs. 7–8) could not be located in the available archive and are not included. The earlier training ablation is a distinct experiment and is not a substitute for those records. The main publication-result generator does not regenerate that table or those figures, or Appendix Fig. A1. Exact full retraining and full fresh evaluation on a clean installation have not been established for this compact distribution. Numerical differences may occur across platforms and software versions.

## Release verification

The renamed layout was checked in a separate Linux CPU working copy: the environment smoke test passed, all 20 trained checkpoints loaded successfully, and one nominal and one episode per OOD scenario were evaluated for each of the seven methods (28 episodes total, training seed 123 for learned policies). The seven publication tables were regenerated, and all 14 raw and formatted CSV exports matched the previous compact distribution byte-for-byte. These checks used an existing environment (Python 3.13.5, PyTorch 2.10.0+cpu, pandas 2.2.3); they do not constitute full retraining or a clean-install reproduction of all experiments.

## Citation

Bibliographic citation information can be updated upon publication of the associated article.
