from docx_helpers import *
from values import *
import sys
def part3(d):
    d.add_page_break()
    d.add_heading("Appendix A. Derivations", level=1)
    d.add_heading("A.1 Gradient and Hessian of the logistic loss", level=2)
    para(d, "Write z_i = βᵀx_i and p_i = σ(z_i). The sigmoid has the property σ'(z) = σ(z)(1 − σ(z)). The loss in Equation 2 is L(β) = (1/n) Σ [log(1 + exp(z_i)) − y_i z_i]. Differentiating one term with respect to z_i gives")
    eq(d, "d/dzᵢ [ log(1 + exp(zᵢ)) − yᵢ zᵢ ] = exp(zᵢ)/(1 + exp(zᵢ)) − yᵢ = pᵢ − yᵢ.")
    para(d, "Since z_i = βᵀx_i, the chain rule gives ∂z_i/∂β = x_i, so ∇L(β) = (1/n) Σ (p_i − y_i) x_i = (1/n) Xᵀ(p − y), which is the first part of Equation 3. Differentiating once more, the derivative of p_i − y_i with respect to β is p_i(1 − p_i) x_i, so")
    eq(d, "H(β) = (1/n) Σᵢ pᵢ(1 − pᵢ) xᵢ xᵢᵀ = (1/n) Xᵀ W X.")
    para(d, "For any vector v, vᵀHv = (1/n) Σ p_i(1 − p_i)(x_iᵀv)² ≥ 0, so H is positive semidefinite and L is convex. When the columns of X are linearly independent and p_i is strictly between 0 and 1 (which holds for any finite β), H is positive definite, so L is strictly convex and has at most one minimizer. The minimizer exists when the two classes cannot be perfectly separated by a hyperplane, which is the case in the Pima data (the training accuracy is far from 100%). The Newton update β ← β − H^{-1}∇L is the minimizer of the second-order Taylor approximation of L at β, and for a function like this it converges quadratically once β is close to the solution, which is what Figure 3 shows (the gradient norm falls from about 1e-2 to below 1e-10 in the last three steps).")
    d.add_heading("A.2 Why conditioning controls gradient descent", level=2)
    para(d, "Near the minimizer β*, the loss is approximately quadratic with Hessian H* = H(β*), so the gradient descent error e_k = β_k − β* satisfies e_{k+1} ≈ (I − ηH*) e_k. In the eigenbasis of H*, the component along an eigenvector with eigenvalue λ shrinks by the factor |1 − ηλ| per step. Stability requires η < 2/λ_max. With the largest safe step, the slowest direction has |1 − ηλ_min| close to 1 − 2/κ, where κ = λ_max/λ_min is the condition number, so the number of iterations needed grows in proportion to κ. For standardized features κ was 5.2, so a few hundred iterations were enough; for raw features κ was about 2.4 million, so hundreds of thousands of iterations would be needed, which matches Table 3.")
    d.add_heading("A.3 PCA and the SVD", level=2)
    para(d, "Let X_c be the centered n by p data matrix with SVD X_c = U S Vᵀ. The sample covariance matrix is C = X_cᵀX_c/(n − 1) = V (S²/(n − 1)) Vᵀ, so the right singular vectors are the eigenvectors of C and the eigenvalues are s_j²/(n − 1). The first principal component is the unit vector v maximizing vᵀCv, which is v_1, and the variance of the data along it is s_1²/(n − 1). Keeping k components gives the projection X_c V_k, and by the Eckart-Young theorem, X_c V_k V_kᵀ is the closest rank-k matrix to X_c in the Frobenius norm. The total variance is the sum of all the s_j²/(n − 1), which for standardized data equals p = 8, so the share of variance in component j is s_j²/Σ s². For this data the eigenvalues are " + ", ".join(f"{x:.2f}" for x in pv.eigenvalue) + ", which add to 8.00.")
    d.add_heading("A.4 The SVM dual", level=2)
    para(d, "For the soft margin problem in Equation 4, introduce multipliers α_i ≥ 0 for the margin constraints and μ_i ≥ 0 for ξ_i ≥ 0. The Lagrangian is ½‖w‖² + CΣξ_i − Σα_i[y_i(wᵀx_i + b) − 1 + ξ_i] − Σμ_iξ_i. Setting its derivatives with respect to w, b, and ξ_i to zero gives w = Σα_i y_i x_i, Σα_i y_i = 0, and α_i + μ_i = C, so 0 ≤ α_i ≤ C. Substituting back leaves the dual problem")
    eq(d, "maximize  Σᵢ αᵢ − ½ Σᵢ Σⱼ αᵢ αⱼ yᵢ yⱼ K(xᵢ, xⱼ)   subject to   0 ≤ αᵢ ≤ C,   Σᵢ αᵢ yᵢ = 0,")
    para(d, "with K(x_i, x_j) = x_iᵀx_j for the linear SVM. Complementary slackness says α_i = 0 for points strictly outside the margin, 0 < α_i < C for points exactly on the margin, and α_i = C for points inside the margin or misclassified. The points with α_i > 0 are the support vectors, and the decision function depends on only them. In my homework for Section 3.6 I solved this dual directly with a general optimizer and checked it against scikit-learn; in this project I used scikit-learn's solver, because with a grid of 30 settings and 25 folds the speed matters.")

    d.add_heading("Appendix B. Additional tables", level=1)
    rows = []
    for k in range(1, 9):
        n = f"PCA {k} + LR"
        rows.append([str(k), f"{tp.loc[n,'accuracy_mean']:.3f}", f"{tp.loc[n,'auc_mean']:.3f}", f"{tp.loc[n,'f1_mean']:.3f}", f"{tp.loc[n,'recall_mean']:.3f}", f"{tp.loc[n,'precision_mean']:.3f}"])
    table(d, ["Components", "Accuracy", "AUC", "F1", "Recall", "Precision"], rows, "**Table B1.** Logistic regression after PCA with all metrics (means over 25 folds).", widths=[1.0, 0.9, 0.8, 0.8, 0.8, 0.9])
    rows = []
    for j in range(1, 9):
        rows.append([f"PC{j}"] + [f"{ld.loc[c, f'PC{j}']:+.2f}" for c in ld.index])
    table(d, ["", "Preg", "Gluc", "BP", "Skin", "Insul", "BMI", "DPF", "Age"], rows, "**Table B2.** Loadings (weights on the eight standardized features) of all eight principal components. The sign of each component is arbitrary.", widths=[0.6] + [0.7] * 8)

    d.add_heading("Appendix C. Reproducing the results", level=1)
    para(d, "The repository has this structure: README.md (overview and instructions); data/raw/diabetes.csv (the dataset); src/pima_lib.py (logistic regression with Newton and gradient descent, PCA with the SVD, and the corrected resampled t-test); src/run_experiments.py (all experiments, saves tables to results/tables and a log to results/run_log.txt); src/make_figures.py (makes every figure in results/figures from the saved tables); notebooks/ (a notebook that runs the whole workflow); report/ (this paper and the script that builds it); requirements.txt and software-info.md (package versions). To reproduce: install the requirements, then run \"python src/run_experiments.py\" followed by \"python src/make_figures.py\" from the repository root. The experiments use a fixed seed (42) for the fold splits, the inner cross-validation, the tree ensembles, the bootstrap, and the label shuffling.")
    import sklearn, numpy, scipy, pandas, matplotlib, platform
    para(d, f"Software versions used for the results in this paper: Python {platform.python_version()}, NumPy {numpy.__version__}, SciPy {scipy.__version__}, pandas {pandas.__version__}, scikit-learn {sklearn.__version__}, matplotlib {matplotlib.__version__}.")
