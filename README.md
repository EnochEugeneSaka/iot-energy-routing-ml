# Predicting When Energy-Efficient Routing Pays Off in IoT Sensor Networks

A Databricks machine learning pipeline that predicts whether a dynamic routing optimization (Improved Cuckoo Search + Harmony Search, "ICSHSO") will actually improve an IoT sensor network, so it is switched on only where it helps.

**Course:** ISTM 6217 Internet of Things, The George Washington University (Spring 2026)
**Instructor:** Dr. Faith Bradly
**Team SMART:** Enoch Eugene Saka, Flora Phiri, Srinivas Vengaldas, Wilfred Abbeo

---

## The problem

IoT sensor networks run on batteries. Traditional routing wastes energy on redundant transmissions, which drains nodes and raises maintenance costs. Optimized routing such as ICSHSO can help, but running it everywhere costs compute: in our data it was effective in only **9.4% of scenarios** (47 of 500).

**Question:** can a model predict *when* optimization will be effective, so it acts as a trigger instead of always being on?

## Data

- 500 simulated IoT network scenarios from Kaggle ([source link](REPLACE_WITH_KAGGLE_URL)), in `data/iot_energy_management_dataset.csv`
- Network settings: nodes, area, initial energy, transmission rate, routing technique
- Measured outcomes: network lifetime improvement, energy consumption reduction, packet delivery ratio (PDR), end-to-end delay, residual energy utilization, reduction in redundant transmissions
- Target: `Optimization_Effective` (1 = effective, 0 = not effective); 453 vs 47, heavily imbalanced

## Pipeline (Databricks, PySpark, Delta Lake)

A Medallion architecture keeps every stage reproducible:

| Layer | What happens | Delta table |
|---|---|---|
| **Bronze** | Raw CSV loaded unchanged, the source of truth | `bronze_iot_raw` |
| **Silver** | Types cast, median imputation, outliers clipped at the 1st/99th percentile, technique label-encoded | `silver_iot_clean` |
| **Gold** | Engineered features, scaling, train/validation/test splits | `gold_iot_train/val/test` |

Engineered features: Energy Efficiency Score, Network Quality Index (PDR penalized by delay), Node Density, Redundancy Efficiency.

Models compared: Logistic Regression (baseline), a 4-hidden-layer neural network (Keras, batch normalization and dropout), and Random Forest.

## Results

### Corrected evaluation

The submitted notebook applied SMOTE oversampling to all 500 rows **before** splitting, so synthetic copies of minority-class rows reached the test set and inflated the scores. The corrected evaluation in [`src/corrected_evaluation.py`](src/corrected_evaluation.py):

- splits first, then applies scaling and SMOTE to the **training folds only**;
- uses 5-fold stratified cross-validation repeated 5 times, because a single 15% test set contains only 7 effective cases.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.924 | 0.58 | 0.83 | 0.67 | 0.969 |
| Neural network (MLP)* | 0.946 | 0.73 | 0.70 | 0.71 | 0.971 |
| **Random Forest** | **0.981** | **1.00** | **0.80** | **0.88** | **0.997** |
| Always "not effective" | 0.906 | – | 0.00 | – | – |

\*The corrected script uses scikit-learn's `MLPClassifier` with the same layer sizes as the Keras model, so the neural network row approximates the notebook's model.

Accuracy is misleading here because predicting "not effective" every time already scores 90.6%; F1 and precision/recall are the measures to compare. Random Forest remains the best model, and the project's recommendation stands.

### Originally reported (inflated, kept for transparency)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 92.65% | 89.19% | 97.06% | 0.930 |
| Neural Network | 96.32% | 93.15% | 100.00% | 0.965 |
| Random Forest | 99.26% | 100.00% | 98.53% | 0.993 |

## What we learned

1. **Oversample after splitting, never before.** SMOTE before the split leaks information into the test set. In this data, the test set grew from 7 real positives to 68 mostly synthetic ones.
2. **The label is a fixed rule over outcome metrics.** `Optimization_Effective` is 1 exactly when the technique is ICSHSO-based **and** PDR > 85% **and** lifetime improvement > 20% **and** energy reduction > 15% (the rule matches 100% of rows). The models largely rediscover this rule, which is why PDR and lifetime improvement top the feature importances.
3. **Predicting before deployment is the open problem.** Those outcome metrics are only known after the network runs. Using only settings known in advance (nodes, area, initial energy, transmission rate, technique), the best model reaches about **0.74 ROC AUC**. A useful pre-deployment trigger needs data from real networks.

## Recommendation

Use Random Forest as a **trigger**: keep ICSHSO dormant by default and switch it on when the network shows stress (falling packet delivery, fast battery drain). Its feature importances explain why it recommends optimization. Validate it on real network telemetry before relying on it.

## How to run

```bash
pip install -r requirements.txt
python src/corrected_evaluation.py
```

The notebook in `notebooks/` was written for Databricks (Spark and Delta tables). To run it elsewhere, replace the Spark read and write cells with `pandas.read_csv` and `to_csv`.

## Repository contents

```
notebooks/FP_Data_ingestion.ipynb      Databricks notebook as submitted (see note at top)
src/corrected_evaluation.py            Corrected evaluation, baseline, label and pre-deployment checks
data/iot_energy_management_dataset.csv The 500-scenario dataset
docs/ISTM_6217_Project_Report.pdf      Project report
docs/presentation.pdf                  Class presentation
```

## License

Code: MIT (see `LICENSE`). Dataset: see its original Kaggle page for terms.
