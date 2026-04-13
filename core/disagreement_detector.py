"""
SOC-AURA 2.0 — Disagreement Detector
======================================
Detects conflicting signal patterns across EDR, SIEM, and NDR tools
within temporally correlated windows. High disagreement between tools
can indicate attacker evasion or sophisticated multi-stage activity.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class DisagreementDetector:
    """
    Detects cross-tool disagreement as an attack signal.

    When EDR marks an alert as low-severity but NDR flags the same host
    as critical (or vice versa), this disagreement itself is a strong
    indicator of attacker sophistication / evasion.
    """

    def __init__(self):
        self.disagreement_scores = []
        self.rf_model = None
        self.feature_importances = {}

    def detect(self, windows: list, ml_results: pd.DataFrame) -> pd.DataFrame:
        """
        Compute disagreement scores for each window.

        Parameters
        ----------
        windows : list of dict
            Alert windows from TemporalCorrelator.
        ml_results : pd.DataFrame
            Results from MLPipeline with risk labels.

        Returns
        -------
        pd.DataFrame
            ml_results augmented with disagreement columns.
        """
        disagreement_records = []

        for w in windows:
            alerts = w["alerts"]
            record = {"window_id": w["window_id"]}

            # ── Severity disagreement across tools ──
            tool_severities = alerts.groupby("source_tool")["severity"].agg(["mean", "max", "count"])

            if len(tool_severities) >= 2:
                # Max severity difference between any two tools
                sev_means = tool_severities["mean"].values
                record["severity_disagreement"] = round(sev_means.max() - sev_means.min(), 4)

                # Tool count imbalance
                counts = tool_severities["count"].values
                record["count_imbalance"] = round(counts.max() / (counts.min() + 1), 4)

                # One tool says high, another says low
                high_tool = tool_severities["mean"].idxmax()
                low_tool = tool_severities["mean"].idxmin()
                record["conflicting_tools"] = f"{high_tool}-vs-{low_tool}"
                record["conflict_magnitude"] = round(
                    tool_severities.loc[high_tool, "max"] -
                    tool_severities.loc[low_tool, "mean"], 4
                )
            else:
                record["severity_disagreement"] = 0.0
                record["count_imbalance"] = 1.0
                record["conflicting_tools"] = "none"
                record["conflict_magnitude"] = 0.0

            # ── Alert type consistency check ──
            alert_types = alerts["alert_type"].unique()
            # Check if benign and malicious-looking types co-occur
            benign_types = {"AUTH_SUCCESS", "FILE_ACCESS", "HTTP_TRAFFIC",
                            "DNS_QUERY", "PROCESS_START"}
            suspicious_types = set(alert_types) - benign_types
            benign_present = bool(set(alert_types) & benign_types)
            suspicious_present = len(suspicious_types) > 0

            record["mixed_signal"] = 1.0 if (benign_present and suspicious_present) else 0.0
            record["suspicious_type_ratio"] = round(
                len(suspicious_types) / max(len(alert_types), 1), 4
            )

            # ── Composite disagreement score ──
            record["disagreement_score"] = round(
                0.35 * record["severity_disagreement"] +
                0.25 * min(record["count_imbalance"] / 5.0, 1.0) +
                0.20 * record["mixed_signal"] +
                0.20 * record["conflict_magnitude"],
                4
            )

            disagreement_records.append(record)

        disagree_df = pd.DataFrame(disagreement_records)

        # ── Train Random Forest on disagreement features for explainability ──
        if len(ml_results) > 5:
            self._train_rf(disagree_df, ml_results)

        # ── Merge with ML results ──
        result = ml_results.merge(
            disagree_df[["window_id", "disagreement_score", "severity_disagreement",
                          "conflicting_tools", "conflict_magnitude", "mixed_signal",
                          "suspicious_type_ratio"]],
            on="window_id", how="left"
        )

        self.disagreement_scores = disagree_df
        print(f"[DISAGREEMENT] Computed disagreement for {len(disagree_df)} windows")
        print(f"[DISAGREEMENT] High-disagreement windows (>0.3): "
              f"{(disagree_df['disagreement_score'] > 0.3).sum()}")
        return result

    def _train_rf(self, disagree_df: pd.DataFrame, ml_results: pd.DataFrame):
        """Train RF on disagreement features to extract importances."""
        try:
            merged = disagree_df.merge(
                ml_results[["window_id", "risk_level"]], on="window_id"
            )
            feature_cols = ["severity_disagreement", "count_imbalance",
                            "mixed_signal", "conflict_magnitude", "suspicious_type_ratio"]
            X = merged[feature_cols].fillna(0).values
            y = merged["risk_level"].values

            if len(np.unique(y)) >= 2:
                self.rf_model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=3)
                self.rf_model.fit(X, y)
                self.feature_importances = dict(
                    zip(feature_cols, self.rf_model.feature_importances_)
                )
        except Exception:
            self.feature_importances = {}

    def get_top_disagreement_features(self, n: int = 5) -> list:
        """Return top disagreement features by importance."""
        if not self.feature_importances:
            return []
        return sorted(
            self.feature_importances.items(), key=lambda x: x[1], reverse=True
        )[:n]

    def get_high_disagreement_windows(self, threshold: float = 0.3) -> pd.DataFrame:
        """Return windows with high disagreement scores."""
        if self.disagreement_scores is None or len(self.disagreement_scores) == 0:
            return pd.DataFrame()
        return self.disagreement_scores[
            self.disagreement_scores["disagreement_score"] >= threshold
        ]
