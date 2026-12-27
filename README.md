# Label-Efficient Anomaly Detection for Industrial Process-Health Monitoring

Code and text of my master's thesis for the MSc Data Science & Society at Tilburg University (2025).

**[Read the thesis (PDF)](thesis/Koen_de_Bonth_DSS_Thesis.pdf)**

CNC machines produce a lot of vibration data, but faults are rare. The thesis asks two questions:

1. Which approach detects faults better under extreme class imbalance: one-class or binary classification?
2. How many labelled faults does a model need to work on another machine, at 95% or more of its original F1 score?

The data are 1,702 machining cycles from three industrial milling machines, of which 70 (4%) are faulty.

## Results

**Experiment 1: one-class versus binary classification** (Table 4 in the thesis)

| Model | Type | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** | Binary | 1.000 | 0.889 | **0.941** |
| LightGBM | Binary | 0.857 | 1.000 | 0.923 |
| One-Class SVM | One-class | 0.444 | 0.222 | 0.296 |
| Isolation Forest | One-class | 0.150 | 0.333 | 0.207 |

**Experiment 2: transfer to another machine.** Four of the six machine pairs reached 95% of the baseline F1 score with at most 16 labelled faults from the new machine. M02 → M03 and M03 → M02 did not reach it.

## Method

1. Split each vibration signal (X, Y and Z axis, 2 kHz) into sub-bands with a wavelet packet transform (Coiflet 8, level 3).
2. Summarise every sub-band with seven statistics, which gives 168 features per cycle.
3. For the binary models, balance the training data with random undersampling followed by SMOTE.
4. Tune with a grid search and evaluate on a stratified 25% hold-out set.

## Repository structure

| Path | Contents |
|---|---|
| `thesis/` | The thesis (PDF) |
| `src/EDA_used_in_thesis.ipynb` | Exploratory data analysis |
| `src/UMAP.ipynb` | UMAP projections of the feature space |
| `src/experiments/EXP1_OCSVM_VS_BINARY.ipynb` | Experiment 1 |
| `src/experiments/EXP2_DEF.ipynb` | Experiment 2 |
| `src/experiments/exp2_*_new.csv` | Results of experiment 2, F1 of the faulty class (the column is named `f1_macro`) |
| `src/experiments/exp2_full_results.csv`, `exp2_summary.csv` | Earlier run of experiment 2, scored with macro F1 |
| `src/Dashboards.pbix` | Power BI dashboards of early experiments |
| `utils/` | Loading data, extracting features and collecting metadata |

`data/`, `export/`, `logs/` and `models/` are created locally and are not in Git.

## Running the code

You need Python 3.11, about 1 GB of disk space for the dataset and at least 8 GB of memory. Each notebook that loads the full dataset uses more than 4 GB, so run them one at a time.

```bash
git clone https://github.com/koendebonth/DSS_Thesis_CNC.git
cd DSS_Thesis_CNC
pip install -r requirements.txt
```

Get the dataset from Bosch Research and copy its `data` folder into this repository:

```bash
git clone --depth 1 https://github.com/boschresearch/CNC_Machining.git ../CNC_Machining
cp -r ../CNC_Machining/data .
```

Create the metadata file that the EDA notebook reads, then open the notebooks:

```bash
python utils/meta_data.py
jupyter lab
```

The grid searches in experiment 1 and the 2,040 model fits in experiment 2 take a while.

With the package versions in `requirements.txt`, the tuned models of experiment 1 give the scores in the table above. In experiment 2, single runs can differ slightly from the stored CSV files, because other package versions were used for the thesis.

## Licence and attribution

- **Code:** BSD 3-Clause, see [LICENSE](LICENSE). `utils/data_loader_utils.py` is adapted from Bosch Research, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Thesis:** © 2025 Koen de Bonth. The BSD licence does not cover the PDF. Figure 3 is from Tnani et al. (2022), CC BY-NC-ND 4.0. Figure 7 is reprinted from Gao and Yan (2011) with permission from Springer Nature.
- **Dataset:** [CNC_Machining](https://github.com/boschresearch/CNC_Machining) by Bosch Research, CC BY 4.0. Not included here. Please cite: Tnani, M.-A., Feil, M., & Diepold, K. (2022). Smart data collection system for brownfield CNC milling machines: A new benchmark dataset for data-driven machine monitoring. *Procedia CIRP, 107*, 131–136. https://doi.org/10.1016/j.procir.2022.04.022
