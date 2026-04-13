"""
SOC-AURA 2.0 — Alert Ingestor & Normalizer
============================================
Loads raw alert data from CSV, normalizes fields, parses JSON features,
and produces clean, structured alert records for downstream processing.
"""

import pandas as pd
import numpy as np
import json
import os


class AlertIngestor:
    """Ingests and normalizes SOC alerts from heterogeneous sources."""

    TOOL_PRIORITY = {"EDR": 3, "NDR": 2, "SIEM": 1}

    def __init__(self, data_path: str = "data/alerts.csv"):
        self.data_path = data_path
        self.raw_df = None
        self.alerts_df = None

    def load(self) -> pd.DataFrame:
        """Load alerts from CSV file."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Alert data not found at {self.data_path}")

        self.raw_df = pd.read_csv(self.data_path, index_col="alert_id")
        self.raw_df["timestamp"] = pd.to_datetime(self.raw_df["timestamp"])
        print(f"[INGESTOR] Loaded {len(self.raw_df)} raw alerts from {self.data_path}")
        return self.raw_df

    def normalize(self, df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Normalize alert fields:
        - Parse raw_features JSON into individual columns
        - Normalize severity to [0, 1]
        - Add tool priority score
        - Add temporal features (minute_of_day, time_bucket)
        """
        if df is None:
            df = self.raw_df.copy()
        else:
            df = df.copy()

        # ── Parse JSON features ──
        features_expanded = df["raw_features"].apply(
            lambda x: json.loads(x) if isinstance(x, str) else x
        )
        features_df = pd.json_normalize(features_expanded)

        # Convert all feature columns to numeric where possible
        for col in features_df.columns:
            features_df[col] = pd.to_numeric(features_df[col], errors="coerce")

        # ── Normalize severity ──
        df["severity_norm"] = df["severity"].clip(0, 1)

        # ── Tool priority score ──
        df["tool_priority"] = df["source_tool"].map(self.TOOL_PRIORITY).fillna(1)

        # ── Temporal features ──
        df["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
        df["time_bucket"] = (
            df["timestamp"].dt.floor("5min")  # 5-minute time buckets
        )

        # ── Merge features ──
        self.alerts_df = pd.concat(
            [df.reset_index(drop=True), features_df.reset_index(drop=True)],
            axis=1,
        )

        # Fill NaN feature columns with 0
        numeric_cols = self.alerts_df.select_dtypes(include=[np.number]).columns
        self.alerts_df[numeric_cols] = self.alerts_df[numeric_cols].fillna(0)

        print(f"[INGESTOR] Normalized {len(self.alerts_df)} alerts with {len(features_df.columns)} extracted features")
        return self.alerts_df

    def get_alert_summary(self) -> dict:
        """Return a summary of ingested alerts."""
        if self.alerts_df is None:
            return {}

        df = self.alerts_df
        return {
            "total_alerts": len(df),
            "time_range": {
                "start": str(df["timestamp"].min()),
                "end": str(df["timestamp"].max()),
                "duration_min": round((df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 60, 1),
            },
            "by_tool": df["source_tool"].value_counts().to_dict(),
            "by_type": df["alert_type"].value_counts().to_dict(),
            "severity_stats": {
                "mean": round(df["severity"].mean(), 3),
                "max": round(df["severity"].max(), 3),
                "std": round(df["severity"].std(), 3),
            },
            "unique_hosts": df["host"].nunique(),
            "time_buckets": df["time_bucket"].nunique(),
        }

    def ingest(self) -> pd.DataFrame:
        """Full ingest pipeline: load → normalize → return."""
        self.load()
        return self.normalize()
