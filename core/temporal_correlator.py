"""
SOC-AURA 2.0 — Temporal Correlation Engine
============================================
Groups alerts into sliding time windows and computes cross-tool
co-occurrence matrices to identify temporally correlated alert clusters.
"""

import pandas as pd
import numpy as np
from collections import defaultdict


class TemporalCorrelator:
    """
    Sliding-window temporal alignment engine.
    Groups alerts into time windows and computes cross-tool correlations.
    """

    def __init__(self, window_size_min: int = 5):
        """
        Parameters
        ----------
        window_size_min : int
            Size of each time window in minutes.
        """
        self.window_size_min = window_size_min
        self.windows = []
        self.co_occurrence_matrix = None
        self.correlation_df = None

    def create_windows(self, df: pd.DataFrame) -> list:
        """
        Group alerts into non-overlapping time windows.

        Returns
        -------
        list of dict
            Each dict contains: window_id, start, end, alerts (DataFrame),
            tool_counts, alert_types, hosts, severity_stats.
        """
        df = df.sort_values("timestamp").copy()

        # Create time bucket column
        df["window_bucket"] = df["timestamp"].dt.floor(f"{self.window_size_min}min")

        self.windows = []
        for i, (bucket, group) in enumerate(df.groupby("window_bucket")):
            window = {
                "window_id": i,
                "start": bucket,
                "end": bucket + pd.Timedelta(minutes=self.window_size_min),
                "alerts": group,
                "alert_count": len(group),
                "tool_counts": group["source_tool"].value_counts().to_dict(),
                "alert_types": group["alert_type"].unique().tolist(),
                "hosts": group["host"].unique().tolist(),
                "severity_mean": round(group["severity"].mean(), 4),
                "severity_max": round(group["severity"].max(), 4),
                "tool_diversity": group["source_tool"].nunique(),
                "host_spread": group["host"].nunique(),
            }
            self.windows.append(window)

        print(f"[TEMPORAL] Created {len(self.windows)} time windows ({self.window_size_min}-min buckets)")
        return self.windows

    def compute_co_occurrence(self) -> pd.DataFrame:
        """
        Compute cross-tool co-occurrence matrix.
        For each window, tracks which tools fire simultaneously.
        """
        tools = ["EDR", "SIEM", "NDR"]
        co_matrix = np.zeros((len(tools), len(tools)), dtype=int)

        for window in self.windows:
            present_tools = list(window["tool_counts"].keys())
            for i, t1 in enumerate(tools):
                for j, t2 in enumerate(tools):
                    if t1 in present_tools and t2 in present_tools:
                        co_matrix[i][j] += 1

        self.co_occurrence_matrix = pd.DataFrame(
            co_matrix, index=tools, columns=tools
        )
        print(f"[TEMPORAL] Co-occurrence matrix computed across {len(self.windows)} windows")
        return self.co_occurrence_matrix

    def compute_window_features(self) -> pd.DataFrame:
        """
        Extract per-window correlation features for ML pipeline.

        Returns
        -------
        pd.DataFrame
            One row per window with correlation features.
        """
        records = []
        for w in self.windows:
            alerts = w["alerts"]
            record = {
                "window_id": w["window_id"],
                "start": w["start"],
                "end": w["end"],
                "alert_count": w["alert_count"],
                "tool_diversity": w["tool_diversity"],
                "host_spread": w["host_spread"],
                "severity_mean": w["severity_mean"],
                "severity_max": w["severity_max"],
                "severity_variance": round(alerts["severity"].var(), 4) if len(alerts) > 1 else 0,
                "edr_count": w["tool_counts"].get("EDR", 0),
                "siem_count": w["tool_counts"].get("SIEM", 0),
                "ndr_count": w["tool_counts"].get("NDR", 0),
                "unique_alert_types": len(w["alert_types"]),
                "alerts_per_min": round(w["alert_count"] / self.window_size_min, 3),
                # Temporal density: how spread out alerts are within the window
                "temporal_density": self._compute_temporal_density(alerts),
                # Cross-tool agreement score
                "cross_tool_score": self._compute_cross_tool_score(w),
            }
            records.append(record)

        self.correlation_df = pd.DataFrame(records)
        print(f"[TEMPORAL] Extracted {len(self.correlation_df.columns)} correlation features per window")
        return self.correlation_df

    def _compute_temporal_density(self, alerts: pd.DataFrame) -> float:
        """Compute how clustered alerts are within a window."""
        if len(alerts) < 2:
            return 0.0
        timestamps = alerts["timestamp"].sort_values()
        diffs = timestamps.diff().dt.total_seconds().dropna()
        if diffs.std() == 0:
            return 1.0
        # Inverse CoV: high density = alerts are evenly/tightly spaced
        return round(1.0 / (1.0 + diffs.std() / (diffs.mean() + 1e-9)), 4)

    def _compute_cross_tool_score(self, window: dict) -> float:
        """
        Score how many different tools agree on alerting in this window.
        Higher score = more tools firing = higher correlation confidence.
        """
        diversity = window["tool_diversity"]
        alert_count = window["alert_count"]
        # Weighted: more tools + more alerts = higher score
        return round((diversity / 3.0) * min(alert_count / 5.0, 1.0), 4)

    def get_high_correlation_windows(self, threshold: float = 0.5) -> list:
        """Return windows with cross-tool score above threshold."""
        if self.correlation_df is None:
            return []
        high = self.correlation_df[
            self.correlation_df["cross_tool_score"] >= threshold
        ]
        return [self.windows[i] for i in high["window_id"].tolist()]

    def correlate(self, df: pd.DataFrame) -> tuple:
        """
        Full correlation pipeline.

        Returns
        -------
        tuple (windows, co_occurrence_matrix, correlation_features_df)
        """
        self.create_windows(df)
        self.compute_co_occurrence()
        self.compute_window_features()
        return self.windows, self.co_occurrence_matrix, self.correlation_df
