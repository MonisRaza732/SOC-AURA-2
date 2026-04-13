"""
SOC-AURA 2.0 — LLM Semantic Resolver (Google Gemini)
=====================================================
Uses Google Gemini API to semantically reason about ambiguous SOC alerts,
resolve cross-tool disagreements, and infer ransomware kill-chain stages.

Falls back to a deterministic rule-based resolver if API is unavailable.
"""

import json
import time
import os

# Try to import Gemini API
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class LLMResolver:
    """
    Semantic alert resolver using Google Gemini LLM.
    Resolves ambiguous, conflicting alerts into kill-chain stage inferences
    with explicit confidence and uncertainty expression.
    """

    KILL_CHAIN_STAGES = {
        0: "Benign / Normal Activity",
        1: "Reconnaissance",
        2: "Initial Access",
        3: "Privilege Escalation",
        4: "Lateral Movement",
        5: "Preparation / Defense Evasion",
        6: "Pre-Encryption Staging",
    }

    # Rule-based patterns for fallback resolver
    STAGE_INDICATORS = {
        1: ["PORT_SCAN", "LDAP_ENUM", "AD_QUERY_SPIKE", "NLTEST_EXEC", "ARP_SWEEP"],
        2: ["PHISHING_CLICK", "POWERSHELL_DOWNLOAD", "C2_BEACON_INIT", "MACRO_EXEC", "VPN_ANOMALY"],
        3: ["CREDENTIAL_DUMP", "PRIV_ACCOUNT_USE", "UAC_BYPASS", "KERBEROAST", "TOKEN_MANIPULATION"],
        4: ["SMB_LATERAL", "RDP_LATERAL", "PSEXEC_EXEC", "WMIC_LATERAL", "PASS_THE_HASH"],
        5: ["VSS_DELETE", "AV_DISABLE", "LOG_CLEAR", "DATA_EXFIL", "BCDEDIT_MOD"],
        6: ["RANSOMWARE_BINARY", "C2_BEACON_RAPID", "MASS_FILE_RENAME", "CRYPTO_API_CALL", "RANSOM_NOTE_DROP"],
    }

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        self.model = None
        self.is_live = False
        self.request_count = 0
        self.last_request_time = 0
        self.results = []

        if GEMINI_AVAILABLE and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.model = genai.GenerativeModel("gemini-1.5-flash")
                self.is_live = True
                print("[LLM RESOLVER] Gemini API connected (Live Mode)")
            except Exception as e:
                print(f"[LLM RESOLVER] Gemini init failed: {e} — using Rule-Based Mode")
                self.is_live = False
        else:
            print("[LLM RESOLVER] No API key / Gemini unavailable — using Rule-Based Mode")

    def _rate_limit(self):
        """Enforce 15 requests/minute rate limit for free tier."""
        now = time.time()
        if now - self.last_request_time < 4.0:  # ~15 per minute
            time.sleep(4.0 - (now - self.last_request_time))
        self.last_request_time = time.time()

    def _build_prompt(self, window_data: dict) -> str:
        """Build a structured prompt for Gemini."""
        prompt = f"""You are a senior SOC analyst specializing in ransomware detection.

Analyze these temporally correlated SOC alerts from a {window_data['time_range']} time window.
The alerts come from multiple security tools (EDR, SIEM, NDR) and may be individually low-confidence or conflicting.

## Alert Summary
- Total alerts: {window_data['alert_count']}
- Tools firing: {window_data['tools']}
- Hosts involved: {window_data['hosts']}
- Average severity: {window_data['avg_severity']:.3f}
- Max severity: {window_data['max_severity']:.3f}
- Cross-tool disagreement score: {window_data['disagreement_score']:.3f}

## Alert Types Observed
{chr(10).join(f"- [{a['tool']}] {a['type']}: {a['desc']} (severity: {a['severity']:.2f})" for a in window_data['alert_details'][:10])}

## Kill-Chain Stages Reference
0: Benign / Normal Activity
1: Reconnaissance (port scans, LDAP enum, network discovery)
2: Initial Access (phishing, PowerShell download, C2 init)
3: Privilege Escalation (credential dump, UAC bypass, Kerberoasting)
4: Lateral Movement (SMB/RDP/PsExec/WMI lateral, Pass-the-Hash)
5: Preparation / Defense Evasion (VSS delete, AV disable, log clear, data exfil)
6: Pre-Encryption Staging (ransomware binary, crypto API, mass file rename)

## Task
Based on these alerts, determine:
1. The most likely ransomware kill-chain stage (0-6)
2. Your confidence level (0.0-1.0)
3. Key evidence supporting your assessment
4. Uncertainty factors that reduce your confidence
5. Recommended analyst action

Respond in this exact JSON format:
{{
    "inferred_stage": <int 0-6>,
    "stage_name": "<string>",
    "confidence": <float 0.0-1.0>,
    "reasoning": "<2-3 sentences explaining the inference>",
    "key_evidence": ["<evidence 1>", "<evidence 2>", "<evidence 3>"],
    "uncertainty_factors": ["<factor 1>", "<factor 2>"],
    "recommended_action": "<string>",
    "alternative_stage": <int 0-6 or null>,
    "alternative_confidence": <float or null>
}}

Return ONLY the JSON, no additional text."""
        return prompt

    def _call_gemini(self, prompt: str) -> dict:
        """Call Gemini API and parse response."""
        self._rate_limit()
        self.request_count += 1

        try:
            response = self.model.generate_content(prompt)
            text = response.text.strip()

            # Extract JSON from response
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            return json.loads(text)
        except Exception as e:
            print(f"[LLM RESOLVER] Gemini API error: {e}")
            return None

    def _rule_based_resolve(self, window_data: dict) -> dict:
        """
        Deterministic fallback resolver.
        Uses pattern matching on alert types to infer kill-chain stage.
        """
        alert_types = [a["type"] for a in window_data["alert_details"]]

        # Score each stage by matching alert types
        stage_scores = {}
        for stage, indicators in self.STAGE_INDICATORS.items():
            matches = sum(1 for t in alert_types if t in indicators)
            if matches > 0:
                # Weight by severity and tool diversity
                avg_sev = window_data["avg_severity"]
                tool_div = len(set(window_data["tools"].split(", "))) / 3.0
                stage_scores[stage] = matches * (0.5 + avg_sev) * (0.5 + tool_div)

        if not stage_scores:
            return {
                "inferred_stage": 0,
                "stage_name": "Benign / Normal Activity",
                "confidence": round(0.6 + window_data["avg_severity"] * 0.2, 3),
                "reasoning": "No attack-stage indicators found in this window. Alert types are consistent with normal operational activity. Tool disagreement is minimal.",
                "key_evidence": ["All alert types are benign category", f"Low average severity ({window_data['avg_severity']:.2f})"],
                "uncertainty_factors": ["Some benign alerts may mask early reconnaissance"],
                "recommended_action": "Continue monitoring — no escalation needed",
                "alternative_stage": 1,
                "alternative_confidence": 0.1,
            }

        # Pick highest scoring stage
        best_stage = max(stage_scores, key=stage_scores.get)
        best_score = stage_scores[best_stage]
        total_score = sum(stage_scores.values())
        confidence = round(min(best_score / (total_score + 1e-9) * 0.8 + 0.15, 0.95), 3)

        # Find second-best stage
        sorted_stages = sorted(stage_scores.items(), key=lambda x: x[1], reverse=True)
        alt_stage = sorted_stages[1][0] if len(sorted_stages) > 1 else None
        alt_conf = round(sorted_stages[1][1] / (total_score + 1e-9) * 0.6, 3) if alt_stage else None

        # Generate reasoning
        matched_types = [t for t in alert_types if t in self.STAGE_INDICATORS.get(best_stage, [])]
        evidence = [f"Alert type '{t}' is a stage-{best_stage} indicator" for t in matched_types[:3]]

        uncertainty = []
        if window_data["disagreement_score"] > 0.3:
            uncertainty.append(f"High cross-tool disagreement ({window_data['disagreement_score']:.2f}) — tools conflict on severity")
        if window_data["avg_severity"] < 0.4:
            uncertainty.append(f"Low average severity ({window_data['avg_severity']:.2f}) reduces confidence")
        if len(stage_scores) > 2:
            uncertainty.append(f"Alerts span {len(stage_scores)} possible kill-chain stages")
        if not uncertainty:
            uncertainty.append("Limited alert volume may not capture full picture")

        actions = {
            1: "Investigate source host for enumeration tools — low urgency",
            2: "Quarantine endpoint and analyze PowerShell/macro activity — medium urgency",
            3: "Check for credential exposure and reset impacted accounts — high urgency",
            4: "Isolate affected subnet segment — high urgency, lateral spread active",
            5: "CRITICAL: Verify backup integrity, re-enable defenses — imminent threat",
            6: "EMERGENCY: Isolate all affected hosts NOW — encryption imminent",
        }

        return {
            "inferred_stage": best_stage,
            "stage_name": self.KILL_CHAIN_STAGES[best_stage],
            "confidence": confidence,
            "reasoning": f"Detected {len(matched_types)} stage-{best_stage} indicators ({', '.join(matched_types[:3])}). "
                         f"Cross-tool correlation shows {'strong' if window_data['disagreement_score'] < 0.3 else 'weak'} agreement. "
                         f"{'Severity escalation detected.' if window_data['max_severity'] > 0.6 else 'Severity remains moderate.'}",
            "key_evidence": evidence,
            "uncertainty_factors": uncertainty,
            "recommended_action": actions.get(best_stage, "Continue monitoring"),
            "alternative_stage": alt_stage,
            "alternative_confidence": alt_conf,
        }

    def resolve_window(self, window: dict, ml_result: dict, disagreement_score: float) -> dict:
        """
        Resolve a single alert window into a kill-chain inference.

        Parameters
        ----------
        window : dict
            Alert window from TemporalCorrelator.
        ml_result : dict
            ML pipeline result for this window.
        disagreement_score : float
            Disagreement score for this window.

        Returns
        -------
        dict
            LLM/rule-based inference with stage, confidence, reasoning.
        """
        alerts = window["alerts"]

        # Build window data for resolution
        window_data = {
            "window_id": window["window_id"],
            "time_range": f"{window['start']} to {window['end']}",
            "alert_count": len(alerts),
            "tools": ", ".join(sorted(alerts["source_tool"].unique())),
            "hosts": ", ".join(sorted(alerts["host"].unique())),
            "avg_severity": alerts["severity"].mean(),
            "max_severity": alerts["severity"].max(),
            "disagreement_score": disagreement_score,
            "ml_risk_label": ml_result.get("risk_label", "UNKNOWN"),
            "anomaly_score": ml_result.get("anomaly_score", 0),
            "alert_details": [
                {
                    "tool": row["source_tool"],
                    "type": row["alert_type"],
                    "desc": row["description"],
                    "severity": row["severity"],
                    "host": row["host"],
                }
                for _, row in alerts.iterrows()
            ],
        }

        # Try Gemini first, fallback to rules
        result = None
        if self.is_live:
            prompt = self._build_prompt(window_data)
            result = self._call_gemini(prompt)

        if result is None:
            result = self._rule_based_resolve(window_data)

        result["window_id"] = window["window_id"]
        result["mode"] = "gemini" if (self.is_live and result is not None) else "rule-based"
        self.results.append(result)
        return result

    def resolve_all(self, windows: list, ml_results_df, disagreement_df) -> list:
        """
        Resolve all windows.

        Returns
        -------
        list of dict
            One inference per window.
        """
        self.results = []
        for w in windows:
            wid = w["window_id"]

            # Get ML result for this window
            ml_row = ml_results_df[ml_results_df["window_id"] == wid]
            ml_result = ml_row.iloc[0].to_dict() if len(ml_row) > 0 else {}

            # Get disagreement score
            if isinstance(disagreement_df, float):
                d_score = disagreement_df
            else:
                d_row = disagreement_df[disagreement_df["window_id"] == wid] if "window_id" in disagreement_df.columns else None
                d_score = d_row.iloc[0].get("disagreement_score", 0) if d_row is not None and len(d_row) > 0 else 0

            self.resolve_window(w, ml_result, d_score)

        print(f"[LLM RESOLVER] Resolved {len(self.results)} windows "
              f"({'Gemini Live' if self.is_live else 'Rule-Based Mode'})")
        return self.results

    def get_mode(self) -> str:
        """Return current resolver mode."""
        return "Gemini Live" if self.is_live else "Rule-Based (Offline)"
