# MAT 422 Final Project: Predicting Diabetes from Eight Basic Health Measurements

**Author:** Laahir (solo project), MAT 422, Arizona State University

## Problem
Predict whether a woman in the Pima Indians Diabetes dataset (768 patients, 8 measurements) has diabetes, and answer three questions:

1. **RQ1:** Does treating the impossible zeros (blood pressure of 0, etc.) as missing and filling them in change the predictions?
2. **RQ2:** How many principal components can be kept before PCA starts to hurt logistic regression?
3. **RQ3:** Does a flexible model (RBF SVM) beat plain logistic regression?

## Main results (repeated stratified 5-fold CV, 25 folds, everything fit inside the training folds)
- Logistic regression (my own Newton's method, checked against scikit-learn): about 77% accuracy, 0.836 ROC AUC.
- RQ1: filling the zeros changes AUC by about +0.006 (95% CI -0.010 to +0.022), not distinguishable from noise.
- RQ2: 6 of 8 components are needed to be within 0.02 AUC (my plan guessed 5, which was wrong).
- RQ3: tuned RBF SVM, random forest, gradient boosting, LDA and linear SVM are all within about 0.002 AUC of logistic regression.
- Full details, figures and tables are in `report/MAT422_Final_Paper.pdf`.

## How to run
```bash
pip install -r requirements.txt
python src/run_experiments.py   # all experiments, about 70 seconds, writes results/tables and results/run_log.txt
python src/make_figures.py      # makes results/figures/*.png
python report/build_report.py   # rebuilds the paper (docx) from the saved results
```
All randomness uses fixed seeds (42), so the numbers should reproduce.

## Repository contents
| Path | What it is |
|---|---|
| `data/raw/diabetes.csv` | The dataset (768 rows). Source: NIDDK Pima Indians Diabetes Database, public GitHub copy `npradaschnor/Pima-Indians-Diabetes-Dataset`, identical to the `plotly/datasets` copy. |
| `src/pima_lib.py` | Logistic regression (Newton and gradient descent), PCA with the SVD, corrected resampled t-test |
| `src/run_experiments.py` | Every experiment in the paper |
| `src/make_figures.py` | Figures |
| `notebooks/MAT422_Final_Project.ipynb` | Notebook that runs the workflow and displays the results |
| `results/` | Saved tables, figures and the run log |
| `report/` | Final paper (docx and pdf) and the scripts that build it |
| `prompts/` | Place for the AI prompt and iteration records (see the note in that folder) |
| `software-info.md`, `requirements.txt` | Environment |
