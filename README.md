# OruntuTanimaProje1

## Veri On Isleme Etkisiyla Diyabet Tahmin Modellerinin Karsilastirmali ve Aciklanabilir Analizi

This repository presents an original academic-style machine learning study that evaluates how preprocessing choices influence diabetes prediction performance and model interpretability.

## Problem Statement

Can model performance and reliability for diabetes prediction be improved by:

1. handling biologically implausible zero values as missing data, and  
2. applying standard feature scaling?

The study investigates these questions using the Pima Indians Diabetes dataset and compares five supervised learning models under controlled experimental settings.

## Methodology

### Experimental Pipelines

- **Pipeline A: Raw Data**  
  The dataset is used without replacing zero values.

- **Pipeline B: Cleaned Data**  
  Invalid zeros in `Glucose`, `BMI`, `Insulin`, `SkinThickness`, and `BloodPressure` are converted to `NaN`, then imputed with median values.

### Scaling Conditions

Each pipeline is evaluated under:

- **No Scaling**
- **StandardScaler**

This creates four comparable configurations:

- `raw_unscaled`
- `raw_scaled`
- `cleaned_unscaled`
- `cleaned_scaled`

### Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest
- XGBoost

### Evaluation Metrics

For every model/configuration pair, the project computes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

and additionally generates:

- Confusion Matrix
- ROC Curve

## Project Structure

```text
.
├── data/
│   └── diabetes.csv
├── reports/
│   └── figures/
├── src/
│   ├── data_preprocessing.py
│   ├── models.py
│   └── evaluation.py
└── main.ipynb
```

## Experiments

Run the notebook:

```bash
jupyter notebook main.ipynb
```

The notebook executes:

1. dataset loading and preprocessing variants
2. model training over all configurations
3. table-based performance comparison
4. confusion matrix and ROC visual diagnostics
5. feature importance (Random Forest/XGBoost)
6. SHAP summary analysis for the strongest tree-based model

## Results

The notebook produces a comparison table in the format:

| Model | Data Type | Scaling | Accuracy | F1 | ROC-AUC |
|-------|-----------|---------|----------|----|---------|
| ...   | ...       | ...     | ...      | ...| ...     |

Along with saved plots in `reports/figures/`.

## Discussion

- **Why KNN often fails without scaling:** KNN uses distance calculations, so high-magnitude features dominate the neighborhood geometry and distort decision boundaries.
- **Why Random Forest performs strongly:** It captures nonlinear interactions and is robust to mixed feature scales and moderate noise.
- **Why Logistic Regression is limited:** It assumes a mostly linear decision surface and cannot naturally model complex interactions unless engineered explicitly.
- **Why XGBoost often performs best:** Boosting iteratively focuses on difficult samples and captures rich nonlinear structure with strong bias-variance control.

## Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Then execute `main.ipynb` from the repository root.

## License

MIT License (`LICENSE`).
