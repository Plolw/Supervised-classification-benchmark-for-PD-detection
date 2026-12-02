import os

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CSV_PATH = "../data/pd_speech_features.csv"
RESULTS_DIR = "../results"
RANDOM_STATE = 42


# Load dataset and separate features, labels, and patient groups
def load_dataset(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, header=1)
    df.columns = [c.strip() for c in df.columns]
    groups = df["id"].values
    y = df["class"].astype(int).values
    feature_df = df.drop(columns=["id", "class"])
    return feature_df.values, y, groups, feature_df.columns.to_numpy()


# Split data by patient group, selecting the fold with 51 test subjects
def split_by_patient(X, y, groups, random_state=RANDOM_STATE):
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    selected_split = None
    for train_idx, test_idx in outer_cv.split(X, y, groups):
        if len(np.unique(groups[test_idx])) == 51:
            selected_split = (train_idx, test_idx)
            break
    if selected_split is None:
        selected_split = next(outer_cv.split(X, y, groups))
    train_idx, test_idx = selected_split
    return (
        X[train_idx],
        y[train_idx],
        groups[train_idx],
        X[test_idx],
        y[test_idx],
        groups[test_idx],
    )


# Save matplotlib figure to disk and release memory
def save_figure(fig, results_dir, filename):
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, filename)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved to: {save_path}")


# Verify KKT optimality, duality gap, conditioning, and sparsity
def run_verification(X, y, groups, random_state=RANDOM_STATE):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, _ = next(sgkf.split(X, y, groups))
    X_train = StandardScaler().fit_transform(X[train_idx])
    y_train = y[train_idx]

    n, p = X_train.shape
    y_pm = np.where(y_train == 1, 1.0, -1.0)

    # Check Linear SVM KKT residuals and duality gap
    C = 1.0
    svc = SVC(kernel="linear", C=C, tol=1e-12)
    svc.fit(X_train, y_pm)

    alpha = np.zeros(n)
    alpha[svc.support_] = y_pm[svc.support_] * svc.dual_coef_[0]
    w_svm = X_train.T @ (alpha * y_pm)
    b_svm = float(svc.intercept_[0])

    margins = y_pm * (X_train @ w_svm + b_svm)
    xi = np.maximum(0.0, 1.0 - margins)

    res_stationarity = abs(np.dot(alpha, y_pm))
    res_primal_feas = max(0.0, np.max(1.0 - xi - margins), np.max(-xi))
    res_dual_feas = max(0.0, np.max(-alpha), np.max(alpha - C))
    res_comp_slackness = max(
        np.max(np.abs(alpha * (1.0 - xi - margins))),
        np.max(np.abs((C - alpha) * xi)),
    )
    duality_gap = abs(
        (0.5 * np.dot(w_svm, w_svm) + C * np.sum(xi))
        - (np.sum(alpha) - 0.5 * np.dot(w_svm, w_svm))
    )
    sv_ratio = np.mean(alpha > 1e-5)

    # Evaluate L2 logistic regression condition number and solver iterations
    lam_max_data = float(eigh((X_train.T @ X_train) / n, eigvals_only=True)[-1])
    logreg_l2_rows = []
    for lam2 in (1e-4, 1e-2, 1e0):
        L = 0.25 * lam_max_data + lam2
        kappa = L / lam2
        clf = LogisticRegression(
            penalty="l2",
            C=1.0 / (n * lam2),
            solver="newton-cholesky",
            tol=1e-5,
            max_iter=200,
        )
        clf.fit(X_train, y_train)
        logreg_l2_rows.append((lam2, kappa, int(clf.n_iter_[0])))

    # Evaluate Elastic Net subgradient residual and feature sparsity
    lam2_fixed = 1e-1
    enet_rows = []
    for lam1 in (1e-3, 1e-2, 1e-1):
        clf_enet = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=1.0 / (n * (lam1 + lam2_fixed)),
            l1_ratio=lam1 / (lam1 + lam2_fixed),
            tol=1e-5,
            max_iter=5000,
            random_state=random_state,
        )
        clf_enet.fit(X_train, y_train)
        w_en = clf_enet.coef_.ravel()
        b_en = float(clf_enet.intercept_[0])

        z = y_pm * (X_train @ w_en + b_en)
        probs_neg = expit(-z)
        grad_w = -(X_train.T @ (y_pm * probs_neg)) / n + lam2_fixed * w_en
        grad_b = -float(np.mean(y_pm * probs_neg))

        nz = w_en != 0.0
        res_nz = (
            np.max(np.abs(grad_w[nz] + lam1 * np.sign(w_en[nz]))) if np.any(nz) else 0.0
        )
        res_zr = (
            np.max(np.maximum(0.0, np.abs(grad_w[~nz]) - lam1)) if np.any(~nz) else 0.0
        )
        res_subgrad = max(abs(grad_b), res_nz, res_zr)

        n_active = int(np.sum(nz))
        sparsity_pct = (1.0 - n_active / p) * 100.0
        enet_rows.append((lam1, lam2_fixed, res_subgrad, n_active, sparsity_pct))

    print("=== KKT & OPTIMIZATION VERIFICATION ===")
    print("Linear SVM KKT:")
    print(f"Dual Stationarity: {res_stationarity:.2e}")
    print(f"Primal Feasibility: {res_primal_feas:.2e}")
    print(f"Dual Feasibility: {res_dual_feas:.2e}")
    print(f"Complementary Slackness: {res_comp_slackness:.2e}")
    print(f"Duality Gap: {duality_gap:.2e}")
    print(f"Active Support Vector Ratio: {sv_ratio * 100:.2f}%")

    print("\nL2 Logistic Regression Conditioning:")
    for lam2, kappa, n_iters in logreg_l2_rows:
        print(f"lambda2={lam2:.0e}, kappa={kappa:.2e}, iterations={n_iters}")

    print("\nElastic Net (L1 + L2) Subgradient & Sparsity:")
    for lam1, lam2, res_sg, n_act, sp_pct in enet_rows:
        print(
            f"lambda1={lam1:.0e}, lambda2={lam2:.0e}, "
            f"subgradient_residual={res_sg:.2e}, active_features={n_act}/{p} (sparsity={sp_pct:.1f}%)"
        )


# Define baseline and candidate models with hyperparameter grids
def get_models_and_grids(random_state=RANDOM_STATE):
    return {
        "Baseline Tree (depth 3)": (
            DecisionTreeClassifier(max_depth=3, random_state=random_state),
            None,
        ),
        "Logistic Regression (L2)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(penalty="l2", solver="newton-cholesky", max_iter=500)),
            ]),
            {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]},
        ),
        "Logistic Regression (L1 + L2)": (
            Pipeline([
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        tol=1e-4,
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]),
            {
                "clf__C": [1e-2, 1e-1, 0.5, 1.0, 5.0],
                "clf__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
        "Linear SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="linear", probability=True, random_state=random_state)),
            ]),
            {"clf__C": [0.1, 1.0, 10.0, 50.0]},
        ),
        "RBF-Kernel SVM": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, random_state=random_state)),
            ]),
            {
                "clf__C": [0.1, 1.0, 10.0, 50.0],
                "clf__gamma": ["scale", 1e-3, 1e-2],
            },
        ),
        "Decision Tree (CART)": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "max_depth": [3, 5, 8, None],
                "min_samples_leaf": [1, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "n_estimators": [100, 300],
                "max_depth": [5, 10, None],
            },
        ),
        "MLP (Neural Network)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(max_iter=1000, random_state=random_state)),
            ]),
            {
                "clf__hidden_layer_sizes": [(32,), (64,), (128,)],
                "clf__alpha": [1e-3, 1e-2, 1e-1],
            },
        ),
    }


# Plot overlaid test ROC curves and 2x4 confusion matrices
def plot_roc_and_confusion(results, results_dir):
    short_names = [
        "Baseline (Tree d=3)",
        "LogReg (L2)",
        "LogReg (L1+L2)",
        "Linear SVM",
        "RBF-Kernel SVM",
        "Decision Tree (CART)",
        "Random Forest",
        "MLP (Neural Net)",
    ]

    fig = plt.figure(figsize=(16.5, 6.8), dpi=300)
    gs = gridspec.GridSpec(
        2,
        6,
        figure=fig,
        width_ratios=[1.35, 1.35, 1.0, 1.0, 1.0, 1.0],
        wspace=0.35,
        hspace=0.38,
    )

    # Plot ROC curves on the left panel
    ax_roc = fig.add_subplot(gs[:, :2])
    colors = plt.cm.tab10(np.linspace(0, 0.85, len(results)))

    for idx, (r, sname, col) in enumerate(zip(results, short_names, colors)):
        ax_roc.plot(
            r["fpr"],
            r["tpr"],
            label=f"{sname} (AUC = {r['test_auc']:.3f})",
            color=col,
            linestyle="--" if idx == 0 else "-",
            linewidth=1.6 if idx == 0 else 2.1,
        )

    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim([-0.02, 1.02])
    ax_roc.set_ylim([-0.02, 1.02])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax_roc.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax_roc.set_title("Test Set ROC Curves (n = 153 recordings)", fontsize=12, fontweight="bold")
    ax_roc.grid(True, linestyle="--", alpha=0.35)
    ax_roc.legend(loc="lower right", fontsize=8.8, frameon=True)

    # Plot confusion matrices on the right grid
    for idx, (r, sname) in enumerate(zip(results, short_names)):
        row = idx // 4
        col = 2 + (idx % 4)
        ax_cm = fig.add_subplot(gs[row, col])

        cm = r["cm"]
        ax_cm.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0, vmax=cm.sum() * 0.75)
        ax_cm.set_title(sname, fontsize=9.5, fontweight="bold", pad=6)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["0", "1"], fontsize=8.5)
        ax_cm.set_yticklabels(["0", "1"], fontsize=8.5)

        if row == 1:
            ax_cm.set_xlabel("Predicted", fontsize=8.5)
        if col == 2:
            ax_cm.set_ylabel("Actual", fontsize=8.5)

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j,
                    i,
                    f"{cm[i, j]}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black",
                )

    save_figure(fig, results_dir, "roc_and_confusion.pdf")


# Tune and evaluate all benchmark models using patient-grouped CV
def run_benchmark(
    X_train,
    y_train,
    groups_train,
    X_test,
    y_test,
    groups_test,
    results_dir,
    random_state=RANDOM_STATE,
):
    print("\n=== MODEL BENCHMARK ===")
    print(
        f"Train/CV set: {len(y_train)} recordings ({len(np.unique(groups_train))} patients) | "
        f"Test set: {len(y_test)} recordings ({len(np.unique(groups_test))} patients)\n"
    )

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    models = get_models_and_grids(random_state=random_state)

    results = []
    for name, (estimator, param_grid) in models.items():
        if param_grid is None:
            cv_scores = cross_val_score(
                estimator,
                X_train,
                y_train,
                groups=groups_train,
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=-1,
            )
            cv_mean, cv_std = float(np.mean(cv_scores)), float(np.std(cv_scores))
            best_model = estimator.fit(X_train, y_train)
            best_params = "fixed (max_depth=3)"
        else:
            grid = GridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                scoring="roc_auc",
                cv=inner_cv,
                refit=True,
                n_jobs=-1,
            )
            grid.fit(X_train, y_train, groups=groups_train)
            idx = grid.best_index_
            cv_mean = float(grid.cv_results_["mean_test_score"][idx])
            cv_std = float(grid.cv_results_["std_test_score"][idx])
            best_model = grid.best_estimator_
            best_params = grid.best_params_

        y_prob = best_model.predict_proba(X_test)[:, 1]
        y_pred = best_model.predict(X_test)

        test_auc = float(roc_auc_score(y_test, y_prob))
        test_bal_acc = float(balanced_accuracy_score(y_test, y_pred))
        test_prec = float(precision_score(y_test, y_pred, zero_division=0))
        test_rec = float(recall_score(y_test, y_pred, zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        print(
            f"{name} -> CV AUC: {cv_mean:.3f} (std: {cv_std:.3f}), "
            f"Test AUC: {test_auc:.3f}, Balanced Acc: {test_bal_acc:.3f}, "
            f"Precision: {test_prec:.3f}, Recall: {test_rec:.3f}, F1: {test_f1:.3f}, "
            f"Best params: {best_params}"
        )

        results.append({
            "name": name,
            "cv_mean": cv_mean,
            "cv_std": cv_std,
            "test_auc": test_auc,
            "test_bal_acc": test_bal_acc,
            "test_prec": test_prec,
            "test_rec": test_rec,
            "test_f1": test_f1,
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr,
        })

    print()
    plot_roc_and_confusion(results, results_dir)


# Plot L1 vs L2 ROC-AUC paths and active feature sparsity
def plot_regularization_paths(C_grid, metrics, best_l1_idx, p, results_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=300)
    c_l1, c_l2 = "#d95f02", "#1b9e77"

    # Plot train and validation ROC-AUC across C
    l1_tr_m = metrics["l1"]["train_auc"][:, 0]
    l1_va_m, l1_va_s = metrics["l1"]["cv_auc"][:, 0], metrics["l1"]["cv_auc"][:, 1]
    l2_tr_m = metrics["l2"]["train_auc"][:, 0]
    l2_va_m, l2_va_s = metrics["l2"]["cv_auc"][:, 0], metrics["l2"]["cv_auc"][:, 1]

    ax1.plot(C_grid, l1_tr_m, "--", color=c_l1, linewidth=1.6, alpha=0.85, label=r"$L_1$ Train ROC-AUC")
    ax1.plot(C_grid, l1_va_m, "-", color=c_l1, linewidth=2.2, label=r"$L_1$ CV ROC-AUC")
    ax1.fill_between(C_grid, l1_va_m - l1_va_s, l1_va_m + l1_va_s, color=c_l1, alpha=0.14)

    ax1.plot(C_grid, l2_tr_m, "--", color=c_l2, linewidth=1.6, alpha=0.85, label=r"$L_2$ Train ROC-AUC")
    ax1.plot(C_grid, l2_va_m, "-", color=c_l2, linewidth=2.2, label=r"$L_2$ CV ROC-AUC")
    ax1.fill_between(C_grid, l2_va_m - l2_va_s, l2_va_m + l2_va_s, color=c_l2, alpha=0.14)

    c_star = C_grid[best_l1_idx]
    ax1.axvline(c_star, color="gray", linestyle=":", linewidth=1.3, label=rf"Optimal $L_1$ ($C^* = {c_star:.2f}$)")

    ax1.set_xscale("log")
    ax1.set_ylim([0.48, 1.02])
    ax1.set_xlabel(r"Inverse Regularization Strength $C$", fontsize=11)
    ax1.set_ylabel("ROC-AUC", fontsize=11)
    ax1.set_title("(a) Train vs. Validation ROC-AUC Paths", fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True)

    # Plot fraction of non-zero weights across C
    l1_act_m, l1_act_s = metrics["l1"]["active_frac"][:, 0], metrics["l1"]["active_frac"][:, 1]
    l2_act_m = metrics["l2"]["active_frac"][:, 0]

    ax2.plot(C_grid, l1_act_m, "-", color=c_l1, linewidth=2.3, label=r"$L_1$ Active Fraction ($\|w\|_0 / p$)")
    ax2.fill_between(
        C_grid,
        np.clip(l1_act_m - l1_act_s, 0.0, 1.0),
        np.clip(l1_act_m + l1_act_s, 0.0, 1.0),
        color=c_l1,
        alpha=0.16,
    )
    ax2.plot(C_grid, l2_act_m, "-", color=c_l2, linewidth=2.0, label=r"$L_2$ Active Fraction (Dense, $100\%$)")

    ax2.axhline(0.15, color="#444444", linestyle="--", linewidth=1.1, label="15% Sparsity Threshold")
    ax2.axvline(c_star, color="gray", linestyle=":", linewidth=1.3)

    best_frac = l1_act_m[best_l1_idx]
    ax2.scatter([c_star], [best_frac], color=c_l1, zorder=5, s=45)
    ax2.annotate(
        f"{best_frac * 100:.1f}% ({int(round(best_frac * p))}/{p})",
        xy=(c_star, best_frac),
        xytext=(c_star * 1.45, min(best_frac + 0.12, 0.85)),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=9.5,
        fontweight="bold",
    )

    ax2.set_xscale("log")
    ax2.set_ylim([-0.03, 1.05])
    ax2.set_xlabel(r"Inverse Regularization Strength $C$", fontsize=11)
    ax2.set_ylabel(r"Fraction of Non-Zero Weights ($\|w\|_0 / p$)", fontsize=11)
    ax2.set_title("(b) Feature Sparsity Induction Across $C$", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="center right", fontsize=8.8, frameon=True)

    fig.tight_layout()
    save_figure(fig, results_dir, "regularization_paths.pdf")


# Compute L1 and L2 logistic regression regularization paths across CV folds
def run_regularization_paths(X_train, y_train, groups_train, results_dir, random_state=RANDOM_STATE):
    n, p = X_train.shape
    print("\n=== REGULARIZATION PATHS ===")
    print(f"Dataset: {n} recordings, {p} features\n")

    # Precompute standardized cross-validation folds
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    folds = []
    for tr_idx, va_idx in cv.split(X_train, y_train, groups_train):
        scaler = StandardScaler()
        folds.append((
            scaler.fit_transform(X_train[tr_idx]),
            y_train[tr_idx],
            scaler.transform(X_train[va_idx]),
            y_train[va_idx],
        ))

    C_grid = np.logspace(-3, 2, 28)
    metrics = {
        "l1": {"train_auc": [], "cv_auc": [], "active_frac": []},
        "l2": {"train_auc": [], "cv_auc": [], "active_frac": []},
    }

    for C in C_grid:
        for pen in ("l1", "l2"):
            tr_aucs, va_aucs, act_fracs = [], [], []
            for X_tr, y_tr, X_va, y_va in folds:
                if pen == "l1":
                    clf = LogisticRegression(
                        penalty="l1",
                        solver="liblinear",
                        C=C,
                        max_iter=5000,
                        random_state=random_state,
                    )
                else:
                    clf = LogisticRegression(
                        penalty="l2",
                        solver="newton-cholesky",
                        C=C,
                        max_iter=500,
                    )

                clf.fit(X_tr, y_tr)
                w = clf.coef_.ravel()

                tr_aucs.append(roc_auc_score(y_tr, clf.predict_proba(X_tr)[:, 1]))
                va_aucs.append(roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1]))
                act_fracs.append(np.sum(w != 0.0) / p)

            metrics[pen]["train_auc"].append((np.mean(tr_aucs), np.std(tr_aucs)))
            metrics[pen]["cv_auc"].append((np.mean(va_aucs), np.std(va_aucs)))
            metrics[pen]["active_frac"].append((np.mean(act_fracs), np.std(act_fracs)))

    for pen in ("l1", "l2"):
        for key in ("train_auc", "cv_auc", "active_frac"):
            metrics[pen][key] = np.array(metrics[pen][key])

    best_l1_idx = int(np.argmax(metrics["l1"]["cv_auc"][:, 0]))
    best_l2_idx = int(np.argmax(metrics["l2"]["cv_auc"][:, 0]))

    c_best_l1 = C_grid[best_l1_idx]
    auc_best_l1 = metrics["l1"]["cv_auc"][best_l1_idx, 0]
    frac_best_l1 = metrics["l1"]["active_frac"][best_l1_idx, 0]

    c_best_l2 = C_grid[best_l2_idx]
    auc_best_l2 = metrics["l2"]["cv_auc"][best_l2_idx, 0]

    print("Summary Metrics:")
    print(
        f"Optimal L1: C = {c_best_l1:.4f}, CV ROC-AUC = {auc_best_l1:.3f}, "
        f"Active features = {frac_best_l1 * 100:.1f}% ({int(round(frac_best_l1 * p))}/{p})"
    )
    print(
        f"Optimal L2: C = {c_best_l2:.4f}, CV ROC-AUC = {auc_best_l2:.3f}, "
        f"Active features = 100.0% ({p}/{p})"
    )
    print(
        f"Overfitting at C = {C_grid[-1]:.1f} (L2): Train AUC = {metrics['l2']['train_auc'][-1, 0]:.3f}, "
        f"CV AUC = {metrics['l2']['cv_auc'][-1, 0]:.3f}\n"
    )

    plot_regularization_paths(C_grid, metrics, best_l1_idx, p, results_dir)


# Convert probabilities to log-odds
def probs_to_logits(probs, eps=1e-6):
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


# Calibrate MLP probabilities via Platt scaling and optimize cost thresholds
def run_calibration_and_thresholds(
    X_train,
    y_train,
    groups_train,
    X_test,
    y_test,
    results_dir,
    random_state=RANDOM_STATE,
):
    os.makedirs(results_dir, exist_ok=True)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=1000, random_state=random_state)),
    ])

    # Collect out-of-fold probability predictions
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    oof_prob = np.zeros(len(y_train))
    fold_id = np.zeros(len(y_train), dtype=int)

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups_train)):
        fold_model = clone(model)
        fold_model.fit(X_train[tr_idx], y_train[tr_idx])
        oof_prob[val_idx] = fold_model.predict_proba(X_train[val_idx])[:, 1]
        fold_id[val_idx] = fold

    # Cross-fit Platt scaling calibrator on out-of-fold logits
    oof_logit = probs_to_logits(oof_prob)
    calibrated_oof = np.zeros(len(y_train))

    for fold in np.unique(fold_id):
        cal_train = fold_id != fold
        cal_valid = fold_id == fold
        calibrator = LogisticRegression()
        calibrator.fit(oof_logit[cal_train], y_train[cal_train])
        calibrated_oof[cal_valid] = calibrator.predict_proba(oof_logit[cal_valid])[:, 1]

    # Fit final calibrator and evaluate on test set
    final_calibrator = LogisticRegression()
    final_calibrator.fit(oof_logit, y_train)

    final_model = clone(model)
    final_model.fit(X_train, y_train)
    test_prob = final_model.predict_proba(X_test)[:, 1]
    calibrated_test = final_calibrator.predict_proba(probs_to_logits(test_prob))[:, 1]

    print("\n=== PROBABILITY CALIBRATION ===")
    print("Brier score before calibration:", round(brier_score_loss(y_test, test_prob), 4))
    print("Brier score after calibration:", round(brier_score_loss(y_test, calibrated_test), 4))

    # Select optimal decision thresholds across FN:FP cost scenarios
    thresholds = np.linspace(0.01, 0.99, 99)
    cost_scenarios = [(1, 1), (3, 1), (5, 1), (10, 1)]
    results = []

    for c_fn, c_fp in cost_scenarios:
        costs = []
        for threshold in thresholds:
            pred = (calibrated_oof >= threshold).astype(int)
            _, fp, fn, _ = confusion_matrix(y_train, pred, labels=[0, 1]).ravel()
            costs.append((c_fn * fn + c_fp * fp) / len(y_train))

        best_threshold = thresholds[np.argmin(costs)]
        test_pred = (calibrated_test >= best_threshold).astype(int)
        tn, fp, fn, _ = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()

        results.append({
            "Cost ratio": f"{c_fn}:{c_fp}",
            "Optimal threshold": best_threshold,
            "Recall": recall_score(y_test, test_pred, zero_division=0),
            "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            "Precision": precision_score(y_test, test_pred, zero_division=0),
            "F1-score": f1_score(y_test, test_pred, zero_division=0),
            "False negatives": fn,
            "False positives": fp,
        })

    results_df = pd.DataFrame(results)
    print("\n=== COST-SENSITIVE THRESHOLD RESULTS ===")
    print(results_df.round(3).to_string(index=False))
    print()

    results_df.to_csv(os.path.join(results_dir, "experiment3_results.csv"), index=False)

    # Plot reliability curves before and after Platt scaling
    frac_before, mean_before = calibration_curve(y_test, test_prob, n_bins=8, strategy="quantile")
    frac_after, mean_after = calibration_curve(y_test, calibrated_test, n_bins=8, strategy="quantile")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(mean_before, frac_before, "o-", label="Before calibration")
    ax.plot(mean_after, frac_after, "s-", label="After Platt scaling")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive frequency")
    ax.set_title("Probability Calibration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, results_dir, "experiment3_calibration.pdf")


# Rank top acoustic features and analyze consistently misclassified subjects
def run_feature_importance_and_failure_analysis(
    X_train,
    y_train,
    X_test,
    y_test,
    groups_test,
    feature_names,
    results_dir,
    top_k=15,
    random_state=RANDOM_STATE,
):
    os.makedirs(results_dir, exist_ok=True)
    top_k = min(top_k, len(feature_names))

    # Compute L1 logistic regression absolute weight importance
    l1_model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                penalty="l1",
                solver="liblinear",
                C=0.11,
                max_iter=5000,
                random_state=random_state,
            ),
        ),
    ])
    l1_model.fit(X_train, y_train)
    l1_importance = np.abs(l1_model.named_steps["clf"].coef_.ravel())
    l1_rank = np.argsort(l1_importance)[::-1][:top_k]

    # Compute RBF-SVM permutation importance on test set
    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma=1e-3, random_state=random_state)),
    ])
    svm_model.fit(X_train, y_train)
    svm_perm = permutation_importance(
        svm_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=20,
        random_state=random_state,
        n_jobs=-1,
    )
    svm_importance = svm_perm.importances_mean
    svm_rank = np.argsort(svm_importance)[::-1][:top_k]

    # Compute Random Forest Gini feature importance
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_importance = rf_model.feature_importances_
    rf_rank = np.argsort(rf_importance)[::-1][:top_k]

    feature_table = pd.DataFrame({
        "Rank": np.arange(1, top_k + 1),
        "L1 Logistic Regression": feature_names[l1_rank],
        "L1 Importance": l1_importance[l1_rank],
        "RBF-SVM": feature_names[svm_rank],
        "Permutation Importance": svm_importance[svm_rank],
        "Random Forest": feature_names[rf_rank],
        "Gini Importance": rf_importance[rf_rank],
    })

    print("\n=== TOP ACOUSTIC FEATURES ===")
    print(feature_table.round(5).to_string(index=False))
    print()

    feature_table.to_csv(os.path.join(results_dir, "experiment4_features.csv"), index=False)

    # Save horizontal bar charts for each feature importance ranking
    rankings = [
        ("L1 Logistic Regression", feature_names[l1_rank], l1_importance[l1_rank]),
        ("RBF-SVM Permutation Importance", feature_names[svm_rank], svm_importance[svm_rank]),
        ("Random Forest Gini Importance", feature_names[rf_rank], rf_importance[rf_rank]),
    ]

    for title, names, values in rankings:
        order = np.argsort(values)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(names[order], values[order])
        ax.set_xlabel("Feature importance")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        filename = f"experiment4_{title.lower().replace(' ', '_').replace('-', '_')}.pdf"
        save_figure(fig, results_dir, filename)

    # Evaluate test predictions across all eight models for failure analysis
    models = {
        "Baseline Tree": DecisionTreeClassifier(max_depth=3, random_state=random_state),
        "Logistic Regression L2": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(penalty="l2", C=0.01, solver="newton-cholesky", max_iter=500)),
        ]),
        "L1 Logistic Regression": l1_model,
        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", C=1.0, random_state=random_state)),
        ]),
        "RBF-SVM": svm_model,
        "CART": DecisionTreeClassifier(max_depth=None, min_samples_leaf=10, random_state=random_state),
        "Random Forest": rf_model,
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=1000, random_state=random_state)),
        ]),
    }

    already_fitted = {"L1 Logistic Regression", "RBF-SVM", "Random Forest"}
    errors = {}
    for name, model in models.items():
        fitted_model = model if name in already_fitted else model.fit(X_train, y_train)
        errors[name] = fitted_model.predict(X_test) != y_test

    error_df = pd.DataFrame(errors)
    error_df["subject_id"] = groups_test
    error_df["true_class"] = y_test
    model_names = list(models.keys())
    error_df["all_models_wrong"] = error_df[model_names].all(axis=1)

    # Find subjects whose three recordings failed across every model
    failure_subjects = []
    for subject_id, subject_data in error_df.groupby("subject_id"):
        if len(subject_data) == 3 and subject_data["all_models_wrong"].all():
            failure_subjects.append({
                "Subject ID": subject_id,
                "True class": subject_data["true_class"].iloc[0],
                "Recordings": len(subject_data),
                "Models": len(model_names),
            })

    failures_df = pd.DataFrame(
        failure_subjects,
        columns=["Subject ID", "True class", "Recordings", "Models"],
    )

    print("\n=== CONSISTENTLY MISCLASSIFIED SUBJECTS ===")
    if failures_df.empty:
        print("No subject had all three recordings misclassified by every model.")
    else:
        print(failures_df.to_string(index=False))

    failures_df.to_csv(os.path.join(results_dir, "experiment4_failure_analysis.csv"), index=False)

    # Summarize overall test error counts and rates per model
    error_summary = pd.DataFrame({
        "Model": model_names,
        "Misclassified recordings": [int(error_df[name].sum()) for name in model_names],
    })
    error_summary["Test recordings"] = len(y_test)
    error_summary["Error rate"] = error_summary["Misclassified recordings"] / error_summary["Test recordings"]

    print("\n=== TEST ERROR SUMMARY ===")
    print(error_summary.round(3).to_string(index=False))

    error_summary.to_csv(os.path.join(results_dir, "experiment4_error_summary.csv"), index=False)


# Execute the full experimental pipeline
def main():
    X, y, groups, feature_names = load_dataset(CSV_PATH)
    X_train, y_train, groups_train, X_test, y_test, groups_test = split_by_patient(
        X, y, groups, random_state=RANDOM_STATE
    )

    run_verification(X, y, groups, random_state=RANDOM_STATE)
    run_benchmark(
        X_train,
        y_train,
        groups_train,
        X_test,
        y_test,
        groups_test,
        RESULTS_DIR,
        random_state=RANDOM_STATE,
    )
    run_regularization_paths(
        X_train,
        y_train,
        groups_train,
        RESULTS_DIR,
        random_state=RANDOM_STATE,
    )
    run_calibration_and_thresholds(
        X_train,
        y_train,
        groups_train,
        X_test,
        y_test,
        RESULTS_DIR,
        random_state=RANDOM_STATE,
    )
    run_feature_importance_and_failure_analysis(
        X_train,
        y_train,
        X_test,
        y_test,
        groups_test,
        feature_names,
        RESULTS_DIR,
        random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    main()