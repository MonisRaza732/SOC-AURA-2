"""
SOC-AURA 2.0 — History Database (SQLite Persistence)
=====================================================
Persists pipeline run results to SQLite for cross-run trend analysis.
Tracks threat escalation/de-escalation over time.
"""

import sqlite3
import os
import json
from datetime import datetime


class HistoryDB:
    """SQLite persistence layer for pipeline run history."""

    def __init__(self, db_path: str = "data/history.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_schema()

    def _init_schema(self):
        """Create tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                total_alerts INTEGER,
                total_windows INTEGER,
                max_stage_reached INTEGER,
                max_stage_name TEXT,
                threat_level TEXT,
                overall_belief REAL,
                overall_uncertainty REAL,
                overall_plausibility REAL,
                critical_windows INTEGER,
                suspicious_windows INTEGER,
                normal_windows INTEGER,
                resolver_mode TEXT,
                stage_distribution TEXT,
                assessment TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS stage_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                window_id INTEGER,
                timestamp TEXT,
                stage INTEGER,
                stage_name TEXT,
                belief REAL,
                uncertainty REAL,
                plausibility REAL,
                confidence REAL,
                risk_label TEXT,
                FOREIGN KEY (run_id) REFERENCES pipeline_runs(run_id)
            )
        """)

        conn.commit()
        conn.close()

    def save_run(self, run_data: dict) -> int:
        """
        Save a pipeline run to the database.

        Parameters
        ----------
        run_data : dict
            Must contain: total_alerts, total_windows, max_stage_reached,
            threat_level, overall_belief, overall_uncertainty, etc.

        Returns
        -------
        int
            The run_id of the saved run.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO pipeline_runs
            (timestamp, total_alerts, total_windows, max_stage_reached,
             max_stage_name, threat_level, overall_belief, overall_uncertainty,
             overall_plausibility, critical_windows, suspicious_windows,
             normal_windows, resolver_mode, stage_distribution, assessment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            run_data.get("total_alerts", 0),
            run_data.get("total_windows", 0),
            run_data.get("max_stage_reached", 0),
            run_data.get("max_stage_name", ""),
            run_data.get("threat_level", ""),
            run_data.get("overall_belief", 0),
            run_data.get("overall_uncertainty", 0),
            run_data.get("overall_plausibility", 0),
            run_data.get("critical_windows", 0),
            run_data.get("suspicious_windows", 0),
            run_data.get("normal_windows", 0),
            run_data.get("resolver_mode", ""),
            json.dumps(run_data.get("stage_distribution", {})),
            run_data.get("assessment", ""),
        ))

        run_id = cursor.lastrowid
        conn.commit()
        conn.close()

        print(f"[HISTORY DB] Saved run #{run_id}")
        return run_id

    def save_stage_history(self, run_id: int, events: list):
        """Save per-window stage history for a run."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for event in events:
            cursor.execute("""
                INSERT INTO stage_history
                (run_id, window_id, timestamp, stage, stage_name,
                 belief, uncertainty, plausibility, confidence, risk_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_id,
                event.get("window_id", 0),
                event.get("timestamp", ""),
                event.get("stage", 0),
                event.get("stage_name", ""),
                event.get("belief", 0),
                event.get("uncertainty_mass", 0),
                event.get("plausibility", 0),
                event.get("confidence", 0),
                event.get("risk_label", ""),
            ))

        conn.commit()
        conn.close()

    def get_all_runs(self) -> list:
        """Retrieve all pipeline run summaries."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM pipeline_runs ORDER BY timestamp DESC")
        rows = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return rows

    def get_trend_data(self) -> dict:
        """
        Get trend data across all runs for visualization.

        Returns
        -------
        dict with lists: timestamps, max_stages, beliefs, uncertainties, threat_levels
        """
        runs = self.get_all_runs()
        if not runs:
            return {"timestamps": [], "max_stages": [], "beliefs": [],
                    "uncertainties": [], "threat_levels": [], "critical_counts": []}

        # Reverse to chronological order
        runs = list(reversed(runs))

        return {
            "timestamps": [r["timestamp"] for r in runs],
            "max_stages": [r["max_stage_reached"] for r in runs],
            "beliefs": [r["overall_belief"] for r in runs],
            "uncertainties": [r["overall_uncertainty"] for r in runs],
            "threat_levels": [r["threat_level"] for r in runs],
            "critical_counts": [r["critical_windows"] for r in runs],
        }

    def get_run_count(self) -> int:
        """Return total number of pipeline runs."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM pipeline_runs")
        count = cursor.fetchone()[0]
        conn.close()
        return count
