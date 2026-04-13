"""
SOC-AURA 2.0 - ML Pipeline (Clustering + Anomaly Detection + Cross-Validation)
================================================================================
Uses DBSCAN for alert window clustering, Isolation Forest for anomaly scoring,
Random Forest for risk classification with full k-fold cross-validation,
and computes precision, recall, F1, accuracy metrics.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import warnings

warnings.filterwarnings("ignore")


class MLPipeline:
    """
    Full data-mining ML pipeline with cross-validation:
    - DBSCAN clusters semantically similar alert windows
    - Isolation Forest scores anomaly severity
    - Random Forest, Gradient Boosting, SVM, KNN trained with k-fold CV
    - Best model selected based on cross-validated F1 score
    - Feature importances extracted for explainability
    """

    RISK_LABELS = {0: "NORMAL", 1: "SUSPICIOUS", 2: "CRITICAL"}

    def __init__(self, eps: float = 1.2, min_samples: int = 2, contamination: float = 0.25, cv_folds: int = 5):
        self.eps = eps
        self.min_samples = min_samples
        self.contamination = contamination
        self.cv_folds = cv_folds
        self.scaler = StandardScaler()
        self.dbscan = None
        self.iso_forest = None
        self.best_model = None
        self.best_model_name = ""
        self.all_models = {}
        self.pca = PCA(n_components=2)
        self.feature_importances = None
        self.feature_names = []
        self.results_df = None
        self.cv_results = {}
        self.classification_metrics = {}
        self.confusion_mat = None
        self.cross_val_scores = {}

    def _get_numeric_features(self, df: pd.DataFrame) -> tuple:
        """Extract numeric feature matrix from DataFrame."""
        exclude_cols = ["window_id", "start", "end"]
        feature_cols = [c for c in df.columns
                        if c not in exclude_cols
                        and df[c].dtype in [np.float64, np.int64, float, int]]
        self.feature_names = feature_cols
        X = df[feature_cols].values
        return X, feature_cols

    def _train_models_with_cv(self, X_scaled: np.ndarray, y: np.ndarray, feature_cols: list):
        """
        Train multiple classifiers with Stratified K-Fold cross-validation.
        Select the best model based on macro F1 score.
        """
        # Define model candidates
        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=150, random_state=42, max_depth=6,
                min_samples_split=3, class_weight="balanced"
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=120, random_state=42, max_depth=4,
                learning_rate=0.1, min_samples_split=3
            ),
            "SVM (RBF)": SVC(
                kernel="rbf", probability=True, random_state=42,
                class_weight="balanced", C=1.0, gamma="scale"
            ),
            "KNN (k=5)": KNeighborsClassifier(
                n_neighbors=min(5, len(X_scaled) - 1), weights="distance"
            ),
        }

        # Stratified K-Fold cross-validation
        n_splits = min(self.cv_folds, min(np.bincount(y)))
        n_splits = max(2, n_splits)  # At least 2 folds
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        scoring_metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

        best_f1 = -1
        best_name = ""

        for name, model in models.items():
            try:
                cv_results = cross_validate(
                    model, X_scaled, y,
                    cv=skf,
                    scoring=scoring_metrics,
                    return_train_score=True,
                    error_score="raise"
                )

                mean_scores = {
                    "accuracy": round(cv_results["test_accuracy"].mean(), 4),
                    "accuracy_std": round(cv_results["test_accuracy"].std(), 4),
                    "precision": round(cv_results["test_precision_macro"].mean(), 4),
                    "precision_std": round(cv_results["test_precision_macro"].std(), 4),
                    "recall": round(cv_results["test_recall_macro"].mean(), 4),
                    "recall_std": round(cv_results["test_recall_macro"].std(), 4),
                    "f1": round(cv_results["test_f1_macro"].mean(), 4),
                    "f1_std": round(cv_results["test_f1_macro"].std(), 4),
                    "train_accuracy": round(cv_results["train_accuracy"].mean(), 4),
                    "fold_scores": cv_results["test_f1_macro"].tolist(),
                }

                self.cross_val_scores[name] = mean_scores

                # Track best model
                if mean_scores["f1"] > best_f1:
                    best_f1 = mean_scores["f1"]
                    best_name = name

                print(f"  [{name}] CV F1={mean_scores['f1']:.4f} (+/-{mean_scores['f1_std']:.4f}), "
                      f"Acc={mean_scores['accuracy']:.4f}, Prec={mean_scores['precision']:.4f}, "
                      f"Rec={mean_scores['recall']:.4f}")

            except Exception as e:
                print(f"  [{name}] CV failed: {e}")
                self.cross_val_scores[name] = {
                    "accuracy": 0, "precision": 0, "recall": 0, "f1": 0,
                    "accuracy_std": 0, "precision_std": 0, "recall_std": 0, "f1_std": 0,
                    "train_accuracy": 0, "fold_scores": [],
                }

        # Train best model on full dataset
        self.best_model_name = best_name if best_name else "Random Forest"
        self.best_model = models[self.best_model_name]
        self.best_model.fit(X_scaled, y)
        self.all_models = {name: m for name, m in models.items()}

        # Final predictions and full metrics
        y_pred = self.best_model.predict(X_scaled)

        self.classification_metrics = {
            "accuracy": round(accuracy_score(y, y_pred), 4),
            "precision_macro": round(precision_score(y, y_pred, average="macro", zero_division=0), 4),
            "recall_macro": round(recall_score(y, y_pred, average="macro", zero_division=0), 4),
            "f1_macro": round(f1_score(y, y_pred, average="macro", zero_division=0), 4),
            "precision_per_class": {
                self.RISK_LABELS[i]: round(v, 4)
                for i, v in enumerate(precision_score(y, y_pred, average=None, zero_division=0))
            },
            "recall_per_class": {
                self.RISK_LABELS[i]: round(v, 4)
                for i, v in enumerate(recall_score(y, y_pred, average=None, zero_division=0))
            },
            "f1_per_class": {
                self.RISK_LABELS[i]: round(v, 4)
                for i, v in enumerate(f1_score(y, y_pred, average=None, zero_division=0))
            },
        }

        self.confusion_mat = confusion_matrix(y, y_pred)

        # Feature importances (from best model if tree-based)
        if hasattr(self.best_model, "feature_importances_"):
            self.feature_importances = dict(
                zip(feature_cols, self.best_model.feature_importances_)
            )
        else:
            # Fallback: train a quick RF just for importances
            rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
            rf_temp.fit(X_scaled, y)
            self.feature_importances = dict(
                zip(feature_cols, rf_temp.feature_importances_)
            )

        print(f"\n  [BEST MODEL] {self.best_model_name} (CV F1={best_f1:.4f})")
        print(f"  [FULL DATA]  Accuracy={self.classification_metrics['accuracy']:.4f}, "
              f"F1={self.classification_metrics['f1_macro']:.4f}")

    def fit_predict(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Full ML pipeline: scale -> cluster -> anomaly score -> cross-validated classify -> label.

        Parameters
        ----------
        feature_df : pd.DataFrame
            Feature matrix from FeatureEngineer.

        Returns
        -------
        pd.DataFrame
            Original features + cluster_id, anomaly_score, risk_label, pca_x, pca_y.
        """
        X, feature_cols = self._get_numeric_features(feature_df)

        # -- Scale features --
        X_scaled = self.scaler.fit_transform(X)

        # -- DBSCAN Clustering --
        self.dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        clusters = self.dbscan.fit_predict(X_scaled)
        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)

        # -- Isolation Forest Anomaly Scoring --
        self.iso_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=150,
        )
        self.iso_forest.fit_predict(X_scaled)
        anomaly_scores = -self.iso_forest.score_samples(X_scaled)
        # Normalize to [0, 1]
        a_min, a_max = anomaly_scores.min(), anomaly_scores.max()
        if a_max > a_min:
            anomaly_scores_norm = (anomaly_scores - a_min) / (a_max - a_min)
        else:
            anomaly_scores_norm = np.zeros_like(anomaly_scores)

        # -- Risk labeling based on anomaly score --
        risk_labels = []
        for score in anomaly_scores_norm:
            if score >= 0.65:
                risk_labels.append(2)  # CRITICAL
            elif score >= 0.35:
                risk_labels.append(1)  # SUSPICIOUS
            else:
                risk_labels.append(0)  # NORMAL
        risk_labels = np.array(risk_labels)

        # -- Cross-Validated Model Training --
        print(f"[ML PIPELINE] Training models with {self.cv_folds}-fold Stratified Cross-Validation...")
        self._train_models_with_cv(X_scaled, risk_labels, feature_cols)

        # -- PCA for 2D visualization --
        if X_scaled.shape[1] >= 2:
            X_pca = self.pca.fit_transform(X_scaled)
        else:
            X_pca = np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])

        # -- Build results DataFrame --
        self.results_df = feature_df.copy()
        self.results_df["cluster_id"] = clusters
        self.results_df["anomaly_score"] = np.round(anomaly_scores_norm, 4)
        self.results_df["risk_level"] = risk_labels
        self.results_df["risk_label"] = [self.RISK_LABELS[r] for r in risk_labels]
        self.results_df["pca_x"] = X_pca[:, 0]
        self.results_df["pca_y"] = X_pca[:, 1]

        print(f"[ML PIPELINE] Clustered into {n_clusters} clusters (+noise)")
        print(f"[ML PIPELINE] Risk distribution: {dict(zip(*np.unique(risk_labels, return_counts=True)))}")
        return self.results_df

    def get_top_features(self, n: int = 10) -> list:
        """Return top N most important features for explainability."""
        if self.feature_importances is None:
            return []
        sorted_feats = sorted(
            self.feature_importances.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_feats[:n]

    def get_cv_results_summary(self) -> dict:
        """Return cross-validation results for all models."""
        return self.cross_val_scores

    def get_classification_metrics(self) -> dict:
        """Return full classification metrics for the best model."""
        return self.classification_metrics

    def get_confusion_matrix(self) -> np.ndarray:
        """Return confusion matrix."""
        return self.confusion_mat

    def get_best_model_name(self) -> str:
        """Return the name of the best model."""
        return self.best_model_name

    def get_cluster_summary(self) -> pd.DataFrame:
        """Summarize each cluster's characteristics."""
        if self.results_df is None:
            return pd.DataFrame()

        summary = self.results_df.groupby("cluster_id").agg({
            "anomaly_score": ["mean", "max"],
            "risk_level": "mean",
        }).round(3)

        summary.columns = ["_".join(col) for col in summary.columns]
        return summary
