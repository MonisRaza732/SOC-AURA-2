"""
SOC-AURA 2.0 — Feature Engineering Module
============================================
Extracts ML-ready features from temporally correlated alert windows.
Produces feature vectors suitable for clustering and anomaly detection.
"""

import pandas as pd
import numpy as np
from collections import Counter
import json


class FeatureEngineer:
    """
    Extracts rich feature vectors from alert windows for ML pipeline.
    """

    # Alert types grouped by semantic category for TF-IDF style encoding
    ALERT_CATEGORIES = {
        "network": ["PORT_SCAN", "LDAP_ENUM", "ARP_SWEEP", "DNS_QUERY",
                     "HTTP_TRAFFIC", "C2_BEACON_INIT", "C2_BEACON_RAPID",
                     "SMB_LATERAL", "WMIC_LATERAL", "DATA_EXFIL", "RANSOM_NOTE_DROP"],
        "endpoint": ["PROCESS_START", "POWERSHELL_DOWNLOAD", "MACRO_EXEC",
                      "NLTEST_EXEC", "CREDENTIAL_DUMP", "UAC_BYPASS",
                      "TOKEN_MANIPULATION", "PSEXEC_EXEC", "PASS_THE_HASH",
                      "VSS_DELETE", "AV_DISABLE", "BCDEDIT_MOD",
                      "RANSOMWARE_BINARY", "CRYPTO_API_CALL"],
        "identity": ["AUTH_SUCCESS", "PHISHING_CLICK", "VPN_ANOMALY",
                      "PRIV_ACCOUNT_USE", "KERBEROAST", "AD_QUERY_SPIKE",
                      "RDP_LATERAL", "LOG_CLEAR", "MASS_FILE_RENAME"],
        "file": ["FILE_ACCESS", "MASS_FILE_RENAME", "RANSOM_NOTE_DROP"],
    }

    def __init__(self):
        self.feature_matrix = None
        self.feature_names = []

    def extract_window_features(self, windows: list, correlation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract comprehensive features from each alert window.

        Parameters
        ----------
        windows : list of dict
            Alert windows from TemporalCorrelator.
        correlation_df : pd.DataFrame
            Correlation features per window.

        Returns
        -------
        pd.DataFrame
            Feature matrix with one row per window.
        """
        records = []
        for w in windows:
            alerts = w["alerts"]
            features = {}

            # ── Basic statistics ──
            features["alert_count"] = len(alerts)
            features["severity_mean"] = alerts["severity"].mean()
            features["severity_max"] = alerts["severity"].max()
            features["severity_std"] = alerts["severity"].std() if len(alerts) > 1 else 0
            features["severity_skew"] = alerts["severity"].skew() if len(alerts) > 2 else 0

            # ── Tool diversity ──
            features["tool_diversity"] = alerts["source_tool"].nunique()
            features["edr_ratio"] = (alerts["source_tool"] == "EDR").mean()
            features["siem_ratio"] = (alerts["source_tool"] == "SIEM").mean()
            features["ndr_ratio"] = (alerts["source_tool"] == "NDR").mean()

            # ── Host spread ──
            features["host_spread"] = alerts["host"].nunique()
            features["server_ratio"] = alerts["host"].str.startswith("SRV").mean()

            # ── Alert type entropy (ambiguity measure) ──
            type_counts = alerts["alert_type"].value_counts(normalize=True)
            features["type_entropy"] = float(-(type_counts * np.log2(type_counts + 1e-10)).sum())
            features["unique_types"] = alerts["alert_type"].nunique()

            # ── Category ratios ──
            all_types = alerts["alert_type"].tolist()
            for cat_name, cat_types in self.ALERT_CATEGORIES.items():
                count = sum(1 for t in all_types if t in cat_types)
                features[f"cat_{cat_name}_ratio"] = count / max(len(all_types), 1)

            # ── Temporal features ──
            if len(alerts) > 1:
                ts_sorted = alerts["timestamp"].sort_values()
                diffs = ts_sorted.diff().dt.total_seconds().dropna()
                features["inter_alert_mean_sec"] = diffs.mean()
                features["inter_alert_std_sec"] = diffs.std()
                features["burst_score"] = 1.0 / (1.0 + diffs.min()) if len(diffs) > 0 else 0
            else:
                features["inter_alert_mean_sec"] = 0
                features["inter_alert_std_sec"] = 0
                features["burst_score"] = 0

            # ── Severity escalation (within window) ──
            if len(alerts) > 2:
                sev_series = alerts.sort_values("timestamp")["severity"].values
                half = len(sev_series) // 2
                first_half = sev_series[:half].mean() if half > 0 else 0
                second_half = sev_series[half:].mean()
                features["severity_escalation"] = second_half - first_half
            else:
                features["severity_escalation"] = 0

            # ── Cross-tool disagreement signal ──
            features["cross_tool_severity_range"] = self._cross_tool_severity_range(alerts)

            # ── Raw feature aggregates ──
            raw_features = self._aggregate_raw_features(alerts)
            features.update(raw_features)

            features["window_id"] = w["window_id"]
            records.append(features)

        self.feature_matrix = pd.DataFrame(records)

        # Merge with correlation features
        if correlation_df is not None:
            merge_cols = [c for c in correlation_df.columns
                          if c not in self.feature_matrix.columns or c == "window_id"]
            self.feature_matrix = self.feature_matrix.merge(
                correlation_df[merge_cols], on="window_id", how="left"
            )

        # Fill any NaN
        numeric_cols = self.feature_matrix.select_dtypes(include=[np.number]).columns
        self.feature_matrix[numeric_cols] = self.feature_matrix[numeric_cols].fillna(0)

        self.feature_names = [c for c in self.feature_matrix.columns if c != "window_id"]
        print(f"[FEATURES] Extracted {len(self.feature_names)} features across {len(self.feature_matrix)} windows")
        return self.feature_matrix

    def _cross_tool_severity_range(self, alerts: pd.DataFrame) -> float:
        """Compute max severity difference between tools in same window."""
        tool_sevs = alerts.groupby("source_tool")["severity"].mean()
        if len(tool_sevs) < 2:
            return 0.0
        return round(tool_sevs.max() - tool_sevs.min(), 4)

    def _aggregate_raw_features(self, alerts: pd.DataFrame) -> dict:
        """Aggregate numeric raw features from alerts."""
        agg = {}
        for _, row in alerts.iterrows():
            try:
                raw = json.loads(row["raw_features"]) if isinstance(row["raw_features"], str) else {}
                for k, v in raw.items():
                    if isinstance(v, (int, float)):
                        key = f"rf_{k}"
                        if key not in agg:
                            agg[key] = []
                        agg[key].append(v)
            except (json.JSONDecodeError, TypeError):
                continue

        result = {}
        for k, values in agg.items():
            result[f"{k}_mean"] = np.mean(values)
            result[f"{k}_max"] = np.max(values)
        return result

    def get_feature_importance_names(self, top_n: int = 10) -> list:
        """Return feature names for explainability."""
        return self.feature_names[:top_n]
