"""
SOC-AURA 2.0 — Dempster-Shafer Confidence & Uncertainty Engine
================================================================
Implements Dempster-Shafer Theory of Evidence to quantify belief,
plausibility, and uncertainty mass for each kill-chain stage inference.

This goes beyond simple confidence scores by expressing:
- Belief: Evidence strongly supporting a hypothesis
- Plausibility: Maximum possible support including ambiguous evidence
- Uncertainty: How much evidence remains unresolved
"""

import numpy as np
import pandas as pd


class ConfidenceEngine:
    """
    Dempster-Shafer uncertainty quantification for kill-chain inferences.
    """

    STAGE_NAMES = {
        0: "Benign",
        1: "Reconnaissance",
        2: "Initial Access",
        3: "Privilege Escalation",
        4: "Lateral Movement",
        5: "Preparation",
        6: "Pre-Encryption",
    }

    def __init__(self):
        self.belief_records = []
        self.combined_assessment = {}

    def compute_belief_masses(self, timeline_events: list, ml_results_df: pd.DataFrame) -> list:
        """
        Compute Dempster-Shafer belief masses for each kill-chain event.

        For each window, combines three evidence sources:
        1. ML Pipeline (anomaly score + cluster risk)
        2. LLM Resolver (inferred stage confidence)
        3. Alert Signal Strength (severity + tool diversity)

        Returns
        -------
        list of dict
            Per-window belief/plausibility/uncertainty records.
        """
        self.belief_records = []

        for event in timeline_events:
            wid = event["window_id"]
            stage = event["stage"]

            # ── Source 1: ML Evidence ──
            ml_row = ml_results_df[ml_results_df["window_id"] == wid]
            if len(ml_row) > 0:
                anomaly = float(ml_row.iloc[0]["anomaly_score"])
                risk_level = int(ml_row.iloc[0]["risk_level"])
                ml_belief = self._ml_to_belief(anomaly, risk_level, stage)
            else:
                ml_belief = {"support": 0.3, "against": 0.1, "uncertain": 0.6}

            # ── Source 2: LLM Evidence ──
            llm_conf = event.get("confidence", 0.5)
            alt_conf = event.get("alternative_confidence") or 0.0
            llm_belief = self._llm_to_belief(llm_conf, alt_conf, stage)

            # ── Source 3: Alert Signal Strength ──
            alert_count = event.get("alert_count", 1)
            tools = event.get("tools", [])
            signal_belief = self._signal_to_belief(alert_count, len(tools), stage)

            # ── Dempster's Rule of Combination ──
            combined = self._dempster_combine([ml_belief, llm_belief, signal_belief])

            record = {
                "window_id": wid,
                "timestamp": event["timestamp"],
                "stage": stage,
                "stage_name": self.STAGE_NAMES.get(stage, f"Stage {stage}"),

                # Individual source beliefs
                "ml_belief": round(ml_belief["support"], 4),
                "ml_uncertainty": round(ml_belief["uncertain"], 4),
                "llm_belief": round(llm_belief["support"], 4),
                "llm_uncertainty": round(llm_belief["uncertain"], 4),
                "signal_belief": round(signal_belief["support"], 4),
                "signal_uncertainty": round(signal_belief["uncertain"], 4),

                # Combined Dempster-Shafer
                "belief": round(combined["support"], 4),
                "disbelief": round(combined["against"], 4),
                "uncertainty_mass": round(combined["uncertain"], 4),
                "plausibility": round(combined["support"] + combined["uncertain"], 4),

                # Derived metrics
                "confidence_band_low": round(combined["support"], 4),
                "confidence_band_high": round(combined["support"] + combined["uncertain"], 4),
                "evidence_strength": self._evidence_strength(combined),
            }

            self.belief_records.append(record)

        self._compute_combined_assessment()
        print(f"[CONFIDENCE] Computed DS belief masses for {len(self.belief_records)} events")
        return self.belief_records

    def _ml_to_belief(self, anomaly_score: float, risk_level: int, stage: int) -> dict:
        """Convert ML pipeline output to belief mass assignment."""
        if stage == 0:
            # For benign: high anomaly score = evidence AGAINST benign
            return {
                "support": max(0, 1.0 - anomaly_score) * 0.7,
                "against": anomaly_score * 0.5,
                "uncertain": 0.3,
            }
        else:
            # For attack stages: anomaly score supports the stage
            support = anomaly_score * 0.6 + (risk_level / 2.0) * 0.2
            return {
                "support": min(support, 0.8),
                "against": max(0, (1.0 - anomaly_score) * 0.15),
                "uncertain": max(0.1, 1.0 - support - (1.0 - anomaly_score) * 0.15),
            }

    def _llm_to_belief(self, confidence: float, alt_confidence: float, stage: int) -> dict:
        """Convert LLM resolver output to belief mass assignment."""
        support = confidence * 0.75
        # Alternative hypothesis creates uncertainty
        alt_mass = alt_confidence * 0.3 if alt_confidence else 0
        uncertain = max(0.1, 1.0 - support - alt_mass * 0.5)

        return {
            "support": min(support, 0.85),
            "against": alt_mass * 0.3,
            "uncertain": uncertain,
        }

    def _signal_to_belief(self, alert_count: int, tool_count: int, stage: int) -> dict:
        """Convert raw alert signal strength to belief mass."""
        # More alerts and more tools = stronger signal
        volume_factor = min(alert_count / 10.0, 1.0)
        diversity_factor = tool_count / 3.0

        if stage == 0:
            support = (1.0 - volume_factor * 0.3) * 0.5
        else:
            support = volume_factor * 0.4 + diversity_factor * 0.3

        return {
            "support": min(support, 0.7),
            "against": max(0, 0.1 - diversity_factor * 0.05),
            "uncertain": max(0.15, 1.0 - support - 0.05),
        }

    def _dempster_combine(self, beliefs: list) -> dict:
        """
        Apply Dempster's Rule of Combination to merge evidence sources.
        """
        combined = beliefs[0].copy()

        for b in beliefs[1:]:
            # Compute conflict
            conflict = (
                combined["support"] * b["against"] +
                combined["against"] * b["support"]
            )

            if conflict >= 1.0:
                # Total conflict — keep uncertain
                combined = {"support": 0.0, "against": 0.0, "uncertain": 1.0}
                continue

            normalization = 1.0 / (1.0 - conflict + 1e-10)

            new_support = normalization * (
                combined["support"] * b["support"] +
                combined["support"] * b["uncertain"] +
                combined["uncertain"] * b["support"]
            )
            new_against = normalization * (
                combined["against"] * b["against"] +
                combined["against"] * b["uncertain"] +
                combined["uncertain"] * b["against"]
            )
            new_uncertain = normalization * (
                combined["uncertain"] * b["uncertain"]
            )

            # Normalize to sum to 1
            total = new_support + new_against + new_uncertain
            if total > 0:
                combined = {
                    "support": new_support / total,
                    "against": new_against / total,
                    "uncertain": new_uncertain / total,
                }
            else:
                combined = {"support": 0.33, "against": 0.33, "uncertain": 0.34}

        return combined

    def _evidence_strength(self, combined: dict) -> str:
        """Classify evidence strength."""
        belief = combined["support"]
        uncertainty = combined["uncertain"]

        if belief >= 0.7 and uncertainty <= 0.2:
            return "STRONG"
        elif belief >= 0.5 and uncertainty <= 0.35:
            return "MODERATE"
        elif belief >= 0.3:
            return "WEAK"
        else:
            return "INSUFFICIENT"

    def _compute_combined_assessment(self):
        """Compute overall system confidence assessment."""
        if not self.belief_records:
            self.combined_assessment = {}
            return

        df = pd.DataFrame(self.belief_records)
        attack_events = df[df["stage"] > 0]

        if len(attack_events) == 0:
            self.combined_assessment = {
                "overall_belief": 0.1,
                "overall_uncertainty": 0.8,
                "assessment": "No significant attack indicators",
                "strength": "INSUFFICIENT",
            }
            return

        self.combined_assessment = {
            "overall_belief": round(attack_events["belief"].mean(), 4),
            "overall_uncertainty": round(attack_events["uncertainty_mass"].mean(), 4),
            "overall_plausibility": round(attack_events["plausibility"].mean(), 4),
            "max_belief": round(attack_events["belief"].max(), 4),
            "min_uncertainty": round(attack_events["uncertainty_mass"].min(), 4),
            "strong_evidence_count": (attack_events["evidence_strength"] == "STRONG").sum(),
            "weak_evidence_count": (attack_events["evidence_strength"] == "WEAK").sum(),
            "assessment": self._overall_assessment(attack_events),
            "strength": self._overall_strength(attack_events),
        }

    def _overall_assessment(self, attack_events: pd.DataFrame) -> str:
        """Generate overall assessment text."""
        max_stage = attack_events["stage"].max()
        avg_belief = attack_events["belief"].mean()
        avg_uncertainty = attack_events["uncertainty_mass"].mean()

        if max_stage >= 5 and avg_belief > 0.5:
            return f"HIGH CONFIDENCE: Ransomware progression to Stage {max_stage} detected with strong evidence. Immediate action required."
        elif max_stage >= 3 and avg_belief > 0.4:
            return f"MODERATE CONFIDENCE: Attack progression to Stage {max_stage}. Evidence supports active intrusion but uncertainty remains at {avg_uncertainty:.0%}."
        elif max_stage >= 1:
            return f"LOW CONFIDENCE: Early-stage indicators detected (Stage {max_stage}). High uncertainty ({avg_uncertainty:.0%}) — requires analyst review."
        return "BASELINE: Normal activity patterns observed."

    def _overall_strength(self, attack_events: pd.DataFrame) -> str:
        """Classify overall evidence strength."""
        avg_belief = attack_events["belief"].mean()
        if avg_belief >= 0.6:
            return "STRONG"
        elif avg_belief >= 0.4:
            return "MODERATE"
        elif avg_belief >= 0.25:
            return "WEAK"
        return "INSUFFICIENT"

    def get_belief_dataframe(self) -> pd.DataFrame:
        """Return belief records as DataFrame."""
        return pd.DataFrame(self.belief_records)

    def get_combined_assessment(self) -> dict:
        """Return overall system assessment."""
        return self.combined_assessment
