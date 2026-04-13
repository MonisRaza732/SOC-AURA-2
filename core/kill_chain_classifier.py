"""
SOC-AURA 2.0 — Kill-Chain Stage Classifier
=============================================
Combines ML cluster labels, LLM stage inferences, and temporal ordering
to produce a complete ransomware kill-chain progression timeline.
Detects stage regression, jumps, and escalation patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime


class KillChainClassifier:
    """
    Maps temporally ordered alert windows to kill-chain stages.
    Produces a progression timeline with confidence and evidence.
    """

    STAGES = {
        0: {"name": "Benign / Normal Activity", "color": "#4ade80", "icon": "✅", "urgency": "none"},
        1: {"name": "Reconnaissance", "color": "#60a5fa", "icon": "🔍", "urgency": "low"},
        2: {"name": "Initial Access", "color": "#fbbf24", "icon": "🚪", "urgency": "medium"},
        3: {"name": "Privilege Escalation", "color": "#f97316", "icon": "⬆️", "urgency": "high"},
        4: {"name": "Lateral Movement", "color": "#ef4444", "icon": "🕸️", "urgency": "high"},
        5: {"name": "Preparation / Defense Evasion", "color": "#dc2626", "icon": "🛡️", "urgency": "critical"},
        6: {"name": "Pre-Encryption Staging", "color": "#991b1b", "icon": "💀", "urgency": "emergency"},
    }

    def __init__(self):
        self.timeline = []
        self.progression = []
        self.max_stage_reached = 0
        self.stage_transitions = []

    def classify(self, windows: list, llm_results: list, ml_results_df: pd.DataFrame) -> list:
        """
        Build the kill-chain progression timeline.

        Parameters
        ----------
        windows : list of dict
            Temporal windows (sorted by time).
        llm_results : list of dict
            LLM resolver inferences per window.
        ml_results_df : pd.DataFrame
            ML pipeline results.

        Returns
        -------
        list of dict
            Ordered KillChainEvent objects.
        """
        # Index LLM results by window_id
        llm_by_window = {r["window_id"]: r for r in llm_results}

        self.timeline = []
        prev_stage = 0

        for w in sorted(windows, key=lambda x: x["start"]):
            wid = w["window_id"]
            llm = llm_by_window.get(wid, {})

            # Get ML risk for this window
            ml_row = ml_results_df[ml_results_df["window_id"] == wid]
            ml_risk = ml_row.iloc[0]["risk_label"] if len(ml_row) > 0 else "NORMAL"
            anomaly_score = float(ml_row.iloc[0]["anomaly_score"]) if len(ml_row) > 0 else 0

            # Inferred stage from LLM
            stage = llm.get("inferred_stage", 0)
            confidence = llm.get("confidence", 0.5)

            # Detect transition type
            if stage > prev_stage:
                if stage - prev_stage > 1:
                    transition = "JUMP"  # Skipped stages — rapid escalation
                else:
                    transition = "ESCALATION"
            elif stage < prev_stage:
                transition = "REGRESSION"  # Attacker backtracking
            elif stage == prev_stage and stage > 0:
                transition = "SUSTAINED"  # Ongoing activity at same stage
            else:
                transition = "STABLE"  # Normal

            event = {
                "window_id": wid,
                "timestamp": str(w["start"]),
                "end_time": str(w["end"]),
                "stage": stage,
                "stage_name": self.STAGES[stage]["name"],
                "stage_icon": self.STAGES[stage]["icon"],
                "stage_color": self.STAGES[stage]["color"],
                "urgency": self.STAGES[stage]["urgency"],
                "confidence": confidence,
                "ml_risk": ml_risk,
                "anomaly_score": anomaly_score,
                "reasoning": llm.get("reasoning", ""),
                "key_evidence": llm.get("key_evidence", []),
                "uncertainty_factors": llm.get("uncertainty_factors", []),
                "recommended_action": llm.get("recommended_action", ""),
                "alternative_stage": llm.get("alternative_stage"),
                "alternative_confidence": llm.get("alternative_confidence"),
                "transition": transition,
                "alert_count": w["alert_count"],
                "hosts": w["hosts"],
                "tools": list(w["tool_counts"].keys()),
                "resolver_mode": llm.get("mode", "rule-based"),
            }

            self.timeline.append(event)
            if stage > self.max_stage_reached:
                self.max_stage_reached = stage
            if transition in ("ESCALATION", "JUMP"):
                self.stage_transitions.append({
                    "from_stage": prev_stage,
                    "to_stage": stage,
                    "timestamp": str(w["start"]),
                    "transition": transition,
                })
            prev_stage = stage

        # Build progression summary
        self._build_progression()

        print(f"[KILL CHAIN] Classified {len(self.timeline)} windows into kill-chain stages")
        print(f"[KILL CHAIN] Max stage reached: {self.max_stage_reached} "
              f"({self.STAGES[self.max_stage_reached]['name']})")
        print(f"[KILL CHAIN] Stage transitions: {len(self.stage_transitions)}")
        return self.timeline

    def _build_progression(self):
        """Build stage progression summary."""
        self.progression = []
        seen_stages = set()

        for event in self.timeline:
            stage = event["stage"]
            if stage > 0 and stage not in seen_stages:
                seen_stages.add(stage)
                self.progression.append({
                    "stage": stage,
                    "stage_name": event["stage_name"],
                    "first_seen": event["timestamp"],
                    "confidence": event["confidence"],
                    "icon": event["stage_icon"],
                    "color": event["stage_color"],
                })

        self.progression.sort(key=lambda x: x["stage"])

    def get_current_threat_level(self) -> dict:
        """Return the current overall threat assessment."""
        if not self.timeline:
            return {"level": "NONE", "stage": 0, "message": "No data processed"}

        # Use the latest non-benign stage
        latest_attack = [e for e in reversed(self.timeline) if e["stage"] > 0]
        if not latest_attack:
            return {
                "level": "LOW",
                "stage": 0,
                "message": "No active ransomware indicators detected",
                "color": "#4ade80",
            }

        latest = latest_attack[0]
        stage = latest["stage"]
        stage_info = self.STAGES[stage]

        urgency_map = {
            "low": "ELEVATED",
            "medium": "HIGH",
            "high": "SEVERE",
            "critical": "CRITICAL",
            "emergency": "EMERGENCY",
        }

        return {
            "level": urgency_map.get(stage_info["urgency"], "ELEVATED"),
            "stage": stage,
            "stage_name": stage_info["name"],
            "message": f"Ransomware kill-chain at Stage {stage}: {stage_info['name']}",
            "color": stage_info["color"],
            "icon": stage_info["icon"],
            "confidence": latest["confidence"],
            "recommended_action": latest["recommended_action"],
            "max_stage_reached": self.max_stage_reached,
        }

    def get_progression_summary(self) -> list:
        """Return the stage progression path."""
        return self.progression

    def get_stage_distribution(self) -> dict:
        """Return count of windows per stage."""
        dist = {}
        for event in self.timeline:
            stage = event["stage"]
            key = f"Stage {stage}: {event['stage_name']}"
            dist[key] = dist.get(key, 0) + 1
        return dist
