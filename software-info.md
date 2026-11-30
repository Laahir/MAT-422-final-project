# Software information

- Python 3.13.18
- NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1, matplotlib 3.11.2
- Runs on a single CPU, no GPU. The full experiment script takes about 70 seconds.
- Why Python: it was the language used in MAT 422, my own logistic regression and PCA are short in NumPy, and scikit-learn gives independent reference implementations to check them against.
- Workflow: scripts in `src/` read `data/raw/diabetes.csv`, write tables to `results/tables/`, a log to `results/run_log.txt`, and figures to `results/figures/`. The paper in `report/` is built from those saved files.
