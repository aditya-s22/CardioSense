import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)
import shap

from src.data_loader import prepare_data, FEATURE_NAMES, FEATURE_METADATA

# Output directory for paper assets
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'research_paper_assets')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# Styling configuration for publication-quality figures
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 9.5
plt.rcParams['ytick.labelsize'] = 9.5
plt.rcParams['legend.fontsize'] = 9.5
plt.rcParams['figure.titlesize'] = 13
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.dpi'] = 300

# Color palette for 5 algorithms
MODEL_COLORS = {
    'logistic_regression': '#1f77b4',  # Classical Blue
    'svm': '#9467bd',                  # Purple
    'random_forest': '#2ca02c',        # Forest Green
    'xgboost': '#ff7f0e',              # High-contrast Amber/Orange
    'knn': '#d62728'                   # Crimson
}

MODEL_DISPLAY_NAMES = {
    'logistic_regression': 'Logistic Regression',
    'svm': 'Support Vector Machine (SVM)',
    'random_forest': 'Random Forest',
    'xgboost': 'XGBoost',
    'knn': 'K-Nearest Neighbors (KNN)'
}

def load_all_models_and_data():
    """Loads dataset, splits, and trained model artifacts."""
    data = prepare_data()
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    
    models = {
        'logistic_regression': joblib.load(os.path.join(models_dir, 'logistic_regression_model.joblib')),
        'svm': joblib.load(os.path.join(models_dir, 'svm_model.joblib')),
        'random_forest': joblib.load(os.path.join(models_dir, 'random_forest_model.joblib')),
        'xgboost': joblib.load(os.path.join(models_dir, 'xgboost_model.joblib')),
        'knn': joblib.load(os.path.join(models_dir, 'knn_model.joblib'))
    }
    
    with open(os.path.join(models_dir, 'best_params.json')) as f:
        best_params = json.load(f)
    with open(os.path.join(models_dir, 'cv_results.json')) as f:
        cv_results = json.load(f)
    with open(os.path.join(models_dir, 'test_metrics.json')) as f:
        test_metrics = json.load(f)
    with open(os.path.join(models_dir, 'confusion_matrices.json')) as f:
        cm_data = json.load(f)
    with open(os.path.join(models_dir, 'shap_summary.json')) as f:
        shap_summary = json.load(f)
        
    return {
        'data': data,
        'models': models,
        'best_params': best_params,
        'cv_results': cv_results,
        'test_metrics': test_metrics,
        'cm_data': cm_data,
        'shap_summary': shap_summary
    }

# =============================================================================
# FIGURE 1: Multi-Model ROC Curves
# =============================================================================
def generate_fig1_roc_curves(env):
    data = env['data']
    models = env['models']
    X_test = data['X_test_scaled']
    y_test = data['y_test']

    fig, ax = plt.subplots(figsize=(7, 6))

    for key, model in models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        label = f"{MODEL_DISPLAY_NAMES[key]} (AUC = {roc_auc:.4f})"
        ax.plot(fpr, tpr, color=MODEL_COLORS[key], lw=2.2, label=label)

    # 45 degree chance diagonal
    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Chance Baseline (AUC = 0.5000)')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontweight='bold')
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Multi-Model Comparison', pad=12, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#d0d0d0')
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig1_roc_curves.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig1_roc_curves.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 1: ROC Curves (PNG & PDF)")

# =============================================================================
# FIGURE 2: Comprehensive Test Set Metrics Bar Chart
# =============================================================================
def generate_fig2_performance_metrics(env):
    test_metrics = env['test_metrics']
    algorithms = list(MODEL_DISPLAY_NAMES.keys())
    metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    n_algos = len(algorithms)
    n_metrics = len(metric_keys)
    x = np.arange(n_metrics)
    width = 0.15

    fig, ax = plt.subplots(figsize=(10, 6))

    for idx, algo in enumerate(algorithms):
        values = [test_metrics[algo][m] * 100 for m in metric_keys]
        offset = (idx - n_algos / 2 + 0.5) * width
        rects = ax.bar(x + offset, values, width, label=MODEL_DISPLAY_NAMES[algo], color=MODEL_COLORS[algo], edgecolor='white', linewidth=0.7)

    ax.set_ylabel('Score (%)', fontweight='bold')
    ax.set_title('Comparative Evaluation on Holdout Test Set (Cleveland Cohort)', pad=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight='bold')
    ax.set_ylim([55, 102])
    ax.legend(loc='upper right', ncol=2, frameon=True, framealpha=0.95, edgecolor='#d0d0d0')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig2_performance_metrics.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig2_performance_metrics.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 2: Comparative Performance Metrics (PNG & PDF)")

# =============================================================================
# FIGURE 3: 5-Fold Stratified Cross-Validation Stability Chart
# =============================================================================
def generate_fig3_cv_metrics(env):
    cv_results = env['cv_results']
    algorithms = list(MODEL_DISPLAY_NAMES.keys())
    
    acc_mean = [cv_results[a]['accuracy_mean'] * 100 for a in algorithms]
    acc_std = [cv_results[a]['accuracy_std'] * 100 for a in algorithms]
    f1_mean = [cv_results[a]['f1_mean'] * 100 for a in algorithms]
    f1_std = [cv_results[a]['f1_std'] * 100 for a in algorithms]
    auc_mean = [cv_results[a]['roc_auc_mean'] * 100 for a in algorithms]
    auc_std = [cv_results[a]['roc_auc_std'] * 100 for a in algorithms]

    x = np.arange(len(algorithms))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 6))

    ax.bar(x - width, acc_mean, width, yerr=acc_std, capsize=4, label='Accuracy (Mean ± Std)', color='#3b82f6', edgecolor='white')
    ax.bar(x, f1_mean, width, yerr=f1_std, capsize=4, label='F1-Score (Mean ± Std)', color='#10b981', edgecolor='white')
    ax.bar(x + width, auc_mean, width, yerr=auc_std, capsize=4, label='ROC-AUC (Mean ± Std)', color='#f59e0b', edgecolor='white')

    ax.set_ylabel('Cross-Validation Score (%)', fontweight='bold')
    ax.set_title('Stratified 5-Fold Cross-Validation Performance and Variance (GridSearchCV Optimized)', pad=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_DISPLAY_NAMES[a].replace(' ', '\n') for a in algorithms], fontweight='bold')
    ax.set_ylim([60, 100])
    ax.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#d0d0d0')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig3_cv_metrics_errorbars.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig3_cv_metrics_errorbars.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 3: 5-Fold Cross-Validation Stability Chart (PNG & PDF)")

# =============================================================================
# FIGURE 4: Confusion Matrices for All 5 Models (Subplots)
# =============================================================================
def generate_fig4_confusion_matrices(env):
    cm_data = env['cm_data']
    algorithms = list(MODEL_DISPLAY_NAMES.keys())

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))

    for idx, algo in enumerate(algorithms):
        ax = axes[idx]
        cm_dict = cm_data[algo]
        # Matrix format: [[TN, FP], [FN, TP]]
        cm = np.array([
            [cm_dict['tn'], cm_dict['fp']],
            [cm_dict['fn'], cm_dict['tp']]
        ])
        total = cm.sum()

        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(MODEL_DISPLAY_NAMES[algo], fontweight='bold', fontsize=10.5, pad=8)
        
        tick_marks = np.arange(2)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(['Healthy\n(Pred 0)', 'Disease\n(Pred 1)'], fontsize=8.5)
        ax.set_yticklabels(['Healthy\n(Actual 0)', 'Disease\n(Actual 1)'], fontsize=8.5)

        thresh = cm.max() / 2.
        labels_map = [['TN', 'FP'], ['FN', 'TP']]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                pct = (val / total) * 100
                tag = labels_map[i][j]
                text_color = "white" if val > thresh else "black"
                ax.text(j, i, f"{val}\n({pct:.1f}%)\n[{tag}]",
                        ha="center", va="center", color=text_color, fontweight='bold', fontsize=9)

    plt.suptitle('Confusion Matrices on Holdout Evaluation Set (N = 61 Patients)', fontsize=13, fontweight='bold', y=1.03)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig4_confusion_matrices.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(FIGURES_DIR, 'fig4_confusion_matrices.pdf'), bbox_inches='tight')
    plt.close(fig)
    print("[+] Generated Figure 4: Confusion Matrices Heatmap (PNG & PDF)")

# =============================================================================
# FIGURE 5: Global SHAP Feature Importance Ranking
# =============================================================================
def generate_fig5_shap_importance(env):
    shap_summary = env['shap_summary']
    feat_imp = shap_summary['feature_importance']
    
    # Sort in ascending order for horizontal bar chart (top feature at top)
    sorted_feats = sorted(feat_imp.items(), key=lambda x: x[1])
    feats = [x[0] for x in sorted_feats]
    vals = [x[1] for x in sorted_feats]
    labels = [f"{FEATURE_METADATA[f]['label']} ({f})" for f in feats]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    # Gradient coloring based on importance value
    norm_vals = np.array(vals) / max(vals)
    colors = [plt.cm.Reds(0.35 + 0.65 * v) for v in norm_vals]

    bars = ax.barh(labels, vals, color=colors, edgecolor='#7f1d1d', linewidth=0.6, height=0.65)

    # Numerical labels beside bars
    for bar, val in zip(bars, vals):
        ax.text(val + 0.012, bar.get_y() + bar.get_height()/2, f"{val:.4f}",
                va='center', ha='left', fontsize=8.5, fontweight='bold', color='#1e293b')

    ax.set_xlabel('Mean Absolute SHAP Value (Average Marginal Contribution on Disease Output)', fontweight='bold')
    ax.set_title('Global Feature Importance Hierarchy via SHAP TreeExplainer', pad=12, fontweight='bold')
    ax.set_xlim([0, max(vals) * 1.15])
    ax.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig5_shap_feature_importance.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig5_shap_feature_importance.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 5: SHAP Global Feature Importance (PNG & PDF)")

# =============================================================================
# FIGURE 6: SHAP Beeswarm Summary Plot
# =============================================================================
def generate_fig6_shap_beeswarm(env):
    data = env['data']
    models = env['models']
    xgb_model = models['xgboost']
    X_test = data['X_test_scaled']
    X_test_raw = data['X_test_raw'].copy()
    
    # Rename columns to human-readable names for publication
    renamed_cols = {f: FEATURE_METADATA[f]['label'] for f in FEATURE_NAMES}
    X_test_renamed = X_test_raw.rename(columns=renamed_cols)

    explainer = shap.TreeExplainer(xgb_model)
    shap_vals = explainer.shap_values(X_test)

    # Extract class 1 attributions
    if isinstance(shap_vals, list):
        shap_vals_class1 = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_vals_class1 = shap_vals[:, :, 1]
    else:
        shap_vals_class1 = shap_vals

    fig = plt.figure(figsize=(9, 6.5))
    shap.summary_plot(
        shap_vals_class1,
        X_test_renamed,
        feature_names=list(renamed_cols.values()),
        show=False,
        plot_size=(9, 6.5)
    )
    plt.title('SHAP Beeswarm Summary Plot (Feature Attribution Distributions)', pad=12, fontweight='bold', fontsize=12)
    plt.xlabel('SHAP Value (Impact on Log-Odds of Heart Disease Presence)', fontweight='bold', fontsize=10)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig6_shap_beeswarm.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(FIGURES_DIR, 'fig6_shap_beeswarm.pdf'), bbox_inches='tight')
    plt.close(fig)
    print("[+] Generated Figure 6: SHAP Beeswarm Summary Plot (PNG & PDF)")

# =============================================================================
# FIGURE 7: Feature Correlation Matrix Heatmap
# =============================================================================
def generate_fig7_correlation_matrix(env):
    data = env['data']
    df = data['X_raw'].copy()
    df['target'] = data['y']

    corr = df.corr()

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)

    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.75, pad=0.03)
    cbar.ax.set_ylabel('Pearson Correlation Coefficient (r)', rotation=-90, va="bottom", fontweight='bold')

    cols = df.columns
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", rotation_mode="anchor", fontweight='bold', fontsize=9)
    ax.set_yticklabels(cols, fontweight='bold', fontsize=9)

    # Annotate numeric values inside each cell
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.iloc[i, j]
            text_color = "white" if abs(val) > 0.4 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=7.5, fontweight='bold')

    ax.set_title('Pearson Correlation Heatmap of Clinical Biomarkers & Target Label', pad=14, fontweight='bold')
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig7_feature_correlation_matrix.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig7_feature_correlation_matrix.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 7: Clinical Correlation Matrix (PNG & PDF)")

# =============================================================================
# FIGURE 8: Precision-Recall Curves
# =============================================================================
def generate_fig8_precision_recall(env):
    data = env['data']
    models = env['models']
    X_test = data['X_test_scaled']
    y_test = data['y_test']

    fig, ax = plt.subplots(figsize=(7, 6))

    for key, model in models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)
        
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        label = f"{MODEL_DISPLAY_NAMES[key]} (AP = {ap:.4f})"
        ax.plot(rec, prec, color=MODEL_COLORS[key], lw=2.2, label=label)

    # Baseline prevalence line
    prevalence = sum(y_test) / len(y_test)
    ax.plot([0, 1], [prevalence, prevalence], 'k--', lw=1.2, label=f'Prevalence Baseline (AP = {prevalence:.3f})')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('Recall / Sensitivity', fontweight='bold')
    ax.set_ylabel('Precision (Positive Predictive Value)', fontweight='bold')
    ax.set_title('Precision-Recall (PR) Curves Multi-Model Comparison', pad=12, fontweight='bold')
    ax.legend(loc='lower left', frameon=True, framealpha=0.95, edgecolor='#d0d0d0')
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()

    fig.savefig(os.path.join(FIGURES_DIR, 'fig8_precision_recall_curves.png'), dpi=300)
    fig.savefig(os.path.join(FIGURES_DIR, 'fig8_precision_recall_curves.pdf'))
    plt.close(fig)
    print("[+] Generated Figure 8: Precision-Recall Curves (PNG & PDF)")

# =============================================================================
# GENERATE LATEX TABLES FILE (latex_tables.tex)
# =============================================================================
def generate_latex_tables(env):
    best_params = env['best_params']
    cv_results = env['cv_results']
    test_metrics = env['test_metrics']
    cm_data = env['cm_data']
    shap_summary = env['shap_summary']

    latex_content = r"""% =============================================================================
% CardioSense: Research Paper Tables for LaTeX / Overleaf
% =============================================================================

% --- TABLE I: GridSearchCV Hyperparameter Tuning Specifications ---
\begin{table}[htbp]
\centering
\caption{GridSearchCV Hyperparameter Optimization Profiles Across Machine Learning Algorithms}
\label{tab:hyperparameters}
\begin{tabular}{p{3.2cm} p{5.5cm} p{5.0cm}}
\hline
\textbf{Algorithm} & \textbf{Hyperparameter Search Space} & \textbf{Optimal Parameter Configuration} \\
\hline
Logistic Regression & $C \in \{0.01, 0.1, 1.0, 5.0, 10.0\}$, Solver $\in \{\text{liblinear}, \text{lbfgs}\}$, Max Iter $= 1000$ & $C = 0.01$, Solver = \texttt{liblinear}, Max Iter $= 1000$ \\
Support Vector Machine (SVM) & $C \in \{0.1, 1.0, 5.0, 10.0\}$, Kernel $\in \{\text{linear}, \text{rbf}\}$, $\gamma \in \{\text{scale}, \text{auto}\}$ & $C = 0.1$, Kernel = \texttt{rbf}, $\gamma = \text{auto}$ \\
Random Forest & $N_{\text{trees}} \in \{50, 100, 200\}$, Depth $\in \{\text{None}, 4, 6, 8\}$, Criterion $\in \{\text{gini}, \text{entropy}\}$ & $N_{\text{trees}} = 200$, Depth $= 4$, Criterion = \texttt{gini}, Min Split $= 2$ \\
XGBoost & $N_{\text{estimators}} \in \{50, 100, 150\}$, Depth $\in \{3, 4, 5\}$, $\eta \in \{0.01, 0.05, 0.1, 0.2\}$, Subsample $\in \{0.8, 1.0\}$ & $N_{\text{est}} = 100$, Depth $= 3$, $\eta = 0.05$, Subsample $= 0.8$, Objective = \texttt{logloss} \\
K-Nearest Neighbors (KNN) & $k \in \{3, 5, 7, 9, 11, 15\}$, Metric $\in \{\text{euclidean}, \text{manhattan}\}$, Weights $\in \{\text{uniform}, \text{distance}\}$ & $k = 11$, Metric = \texttt{manhattan}, Weights = \texttt{uniform} \\
\hline
\end{tabular}
\end{table}

% --- TABLE II: Stratified 5-Fold Cross-Validation Metrics ---
\begin{table}[htbp]
\centering
\caption{Stratified 5-Fold Cross-Validation Performance (Mean $\pm$ Standard Deviation)}
\label{tab:cross_validation}
\begin{tabular}{lccccc}
\hline
\textbf{Algorithm} & \textbf{Accuracy (\%)} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{F1-Score (\%)} & \textbf{ROC-AUC} \\
\hline
"""
    for algo, m in cv_results.items():
        name = MODEL_DISPLAY_NAMES[algo]
        acc = f"{m['accuracy_mean']*100:.2f} $\\pm$ {m['accuracy_std']*100:.2f}"
        prec = f"{m['precision_mean']*100:.2f} $\\pm$ {m['precision_std']*100:.2f}"
        rec = f"{m['recall_mean']*100:.2f} $\\pm$ {m['recall_std']*100:.2f}"
        f1 = f"{m['f1_mean']*100:.2f} $\\pm$ {m['f1_std']*100:.2f}"
        auc_val = f"{m['roc_auc_mean']:.4f} $\\pm$ {m['roc_auc_std']:.4f}"
        latex_content += f"{name} & {acc} & {prec} & {rec} & {f1} & {auc_val} \\\\\n"

    latex_content += r"""\hline
\end{tabular}
\end{table}

% --- TABLE III: Holdout Test Set Evaluation Metrics ---
\begin{table}[htbp]
\centering
\caption{Comparative Performance Evaluation on Independent Holdout Test Set ($N = 61$)}
\label{tab:test_metrics}
\begin{tabular}{lcccccc}
\hline
\textbf{Algorithm} & \textbf{Accuracy (\%)} & \textbf{Precision (\%)} & \textbf{Sensitivity (\%)} & \textbf{Specificity (\%)} & \textbf{F1-Score} & \textbf{ROC-AUC} \\
\hline
"""
    for algo, m in test_metrics.items():
        name = MODEL_DISPLAY_NAMES[algo]
        cm = cm_data[algo]
        spec = (cm['tn'] / (cm['tn'] + cm['fp'])) * 100
        latex_content += (
            f"{name} & {m['accuracy']*100:.2f} & {m['precision']*100:.2f} & "
            f"{m['recall']*100:.2f} & {spec:.2f} & {m['f1']:.4f} & {m['roc_auc']:.4f} \\\\\n"
        )

    latex_content += r"""\hline
\end{tabular}
\end{table}

% --- TABLE IV: Detailed Confusion Matrix Diagnostic Breakdown ---
\begin{table}[htbp]
\centering
\caption{Diagnostic Matrix Statistics and Clinical Predictive Values}
\label{tab:confusion_matrices}
\begin{tabular}{lcccccccc}
\hline
\textbf{Algorithm} & \textbf{TP} & \textbf{FP} & \textbf{FN} & \textbf{TN} & \textbf{Sensitivity} & \textbf{Specificity} & \textbf{PPV} & \textbf{NPV} \\
\hline
"""
    for algo, cm in cm_data.items():
        name = MODEL_DISPLAY_NAMES[algo]
        tp, fp, fn, tn = cm['tp'], cm['fp'], cm['fn'], cm['tn']
        sens = (tp / (tp + fn)) * 100
        spec = (tn / (tn + fp)) * 100
        ppv = (tp / (tp + fp)) * 100
        npv = (tn / (tn + fn)) * 100
        latex_content += f"{name} & {tp} & {fp} & {fn} & {tn} & {sens:.1f}\\% & {spec:.1f}\\% & {ppv:.1f}\\% & {npv:.1f}\\% \\\\\n"

    latex_content += r"""\hline
\end{tabular}
\end{table}

% --- TABLE V: SHAP Global Feature Importance Ranking ---
\begin{table}[htbp]
\centering
\caption{SHAP Feature Attribution Hierarchy and Clinical Risk Modulation}
\label{tab:shap_importance}
\begin{tabular}{clccl}
\hline
\textbf{Rank} & \textbf{Biomarker} & \textbf{Symbol} & \textbf{Mean $|$SHAP$|$} & \textbf{Primary Clinical Risk Direction} \\
\hline
"""
    for rank, (feat, val) in enumerate(shap_summary['feature_importance'].items(), start=1):
        meta = FEATURE_METADATA.get(feat, {})
        label = meta.get('label', feat)
        direction = shap_summary['feature_details'][feat]['direction_summary']
        latex_content += f"{rank} & {label} & \\texttt{{{feat}}} & {val:.4f} & {direction} \\\\\n"

    latex_content += r"""\hline
\end{tabular}
\end{table}
"""

    tex_path = os.path.join(OUTPUT_DIR, 'latex_tables.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(latex_content)
    print(f"[+] Saved LaTeX Tables to {tex_path}")

def main():
    print("=" * 70)
    print("   GENERATING PUBLICATION-QUALITY FIGURES AND TABLES FOR RESEARCH PAPER")
    print("=" * 70)
    env = load_all_models_and_data()
    
    generate_fig1_roc_curves(env)
    generate_fig2_performance_metrics(env)
    generate_fig3_cv_metrics(env)
    generate_fig4_confusion_matrices(env)
    generate_fig5_shap_importance(env)
    generate_fig6_shap_beeswarm(env)
    generate_fig7_correlation_matrix(env)
    generate_fig8_precision_recall(env)
    generate_latex_tables(env)

    print("\n[SUCCESS] All 8 figures and LaTeX tables successfully generated in:")
    print(f"          {FIGURES_DIR}")
    print("=" * 70)

if __name__ == '__main__':
    main()
