"""
SOC-AURA 2.0 — Synthetic SOC Alert Dataset Generator
=====================================================
Generates realistic, temporally-ordered SOC alerts simulating a full 6-stage
ransomware kill-chain attack embedded within benign noise traffic.

Each alert carries:
  - timestamp, source_tool (EDR/SIEM/NDR), alert_type, severity (0.0–1.0)
  - host, description, raw_features dict, ground_truth_stage (0–6)

Stage 0 = Benign baseline noise
Stages 1–6 = Ransomware kill-chain progression
"""

import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import json

# ──────────────────────────────────────────────────────────────
# Kill-Chain Stage Definitions
# ──────────────────────────────────────────────────────────────
KILL_CHAIN_STAGES = {
    0: "Benign / Normal Activity",
    1: "Reconnaissance",
    2: "Initial Access",
    3: "Privilege Escalation",
    4: "Lateral Movement",
    5: "Preparation / Defense Evasion",
    6: "Pre-Encryption Staging",
}

# ──────────────────────────────────────────────────────────────
# Alert Templates per Stage
# ──────────────────────────────────────────────────────────────
ALERT_TEMPLATES = {
    0: [  # Benign
        {"tool": "NDR", "type": "HTTP_TRAFFIC", "sev_range": (0.05, 0.20),
         "desc": "Standard HTTP GET/POST traffic to known CDN endpoints",
         "features": {"bytes_out": (100, 5000), "duration": (0.1, 2.0), "dst_port": 80}},
        {"tool": "SIEM", "type": "AUTH_SUCCESS", "sev_range": (0.02, 0.10),
         "desc": "Successful user authentication via SSO portal",
         "features": {"login_count": (1, 3), "time_of_day": (8, 18), "geo_risk": (0.0, 0.1)}},
        {"tool": "EDR", "type": "PROCESS_START", "sev_range": (0.03, 0.12),
         "desc": "Standard application process started (Office/Browser)",
         "features": {"cpu_pct": (1, 15), "mem_mb": (50, 500), "child_procs": (0, 2)}},
        {"tool": "NDR", "type": "DNS_QUERY", "sev_range": (0.01, 0.08),
         "desc": "DNS resolution for known safe domains",
         "features": {"query_len": (10, 30), "response_time_ms": (5, 50), "nx_domain": 0}},
        {"tool": "SIEM", "type": "FILE_ACCESS", "sev_range": (0.02, 0.10),
         "desc": "User accessed shared drive documents during business hours",
         "features": {"file_count": (1, 10), "sensitivity": (0.0, 0.2), "after_hours": 0}},
    ],
    1: [  # Reconnaissance
        {"tool": "NDR", "type": "PORT_SCAN", "sev_range": (0.25, 0.50),
         "desc": "Sequential port scanning detected from internal host",
         "features": {"ports_scanned": (50, 500), "scan_rate": (10, 100), "dst_hosts": (3, 20)}},
        {"tool": "NDR", "type": "LDAP_ENUM", "sev_range": (0.20, 0.45),
         "desc": "LDAP enumeration queries for domain user/group objects",
         "features": {"queries": (10, 100), "unique_attrs": (5, 20), "duration": (10, 120)}},
        {"tool": "SIEM", "type": "AD_QUERY_SPIKE", "sev_range": (0.15, 0.40),
         "desc": "Anomalous spike in Active Directory lookup queries",
         "features": {"query_count": (50, 300), "baseline_ratio": (3.0, 10.0), "src_accounts": (1, 3)}},
        {"tool": "EDR", "type": "NLTEST_EXEC", "sev_range": (0.30, 0.55),
         "desc": "nltest.exe /dclist execution detected — domain controller enumeration",
         "features": {"cmd_args": 1, "parent_proc": "cmd.exe", "user_is_admin": 0}},
        {"tool": "NDR", "type": "ARP_SWEEP", "sev_range": (0.18, 0.38),
         "desc": "ARP sweep across subnet to discover live hosts",
         "features": {"arp_requests": (20, 200), "subnet_coverage_pct": (30, 90), "duration": (5, 30)}},
    ],
    2: [  # Initial Access
        {"tool": "SIEM", "type": "PHISHING_CLICK", "sev_range": (0.35, 0.60),
         "desc": "User clicked URL in email flagged as potential phishing",
         "features": {"email_score": (0.6, 0.9), "url_reputation": (0.3, 0.7), "attachment": 0}},
        {"tool": "EDR", "type": "POWERSHELL_DOWNLOAD", "sev_range": (0.40, 0.70),
         "desc": "PowerShell.exe invoked IEX(New-Object Net.WebClient).DownloadString",
         "features": {"encoded_cmd": 1, "network_call": 1, "amsi_bypass": (0, 1)}},
        {"tool": "NDR", "type": "C2_BEACON_INIT", "sev_range": (0.30, 0.55),
         "desc": "Periodic outbound HTTPS connections to low-reputation IP",
         "features": {"interval_sec": (30, 120), "jitter_pct": (5, 20), "bytes_out": (100, 500)}},
        {"tool": "EDR", "type": "MACRO_EXEC", "sev_range": (0.35, 0.65),
         "desc": "Office macro executed spawning child process",
         "features": {"parent": "WINWORD.EXE", "child": "cmd.exe", "vba_suspicious": 1}},
        {"tool": "SIEM", "type": "VPN_ANOMALY", "sev_range": (0.25, 0.50),
         "desc": "VPN login from atypical geolocation outside business hours",
         "features": {"geo_distance_km": (500, 8000), "time_offset_hrs": (3, 12), "mfa_used": 0}},
    ],
    3: [  # Privilege Escalation
        {"tool": "EDR", "type": "CREDENTIAL_DUMP", "sev_range": (0.55, 0.80),
         "desc": "LSASS memory access detected — potential credential harvesting",
         "features": {"tool_sig": "mimikatz", "lsass_access": 1, "creds_extracted": (1, 20)}},
        {"tool": "SIEM", "type": "PRIV_ACCOUNT_USE", "sev_range": (0.45, 0.70),
         "desc": "Service account used interactively for first time in 90 days",
         "features": {"account_age_days": (90, 365), "last_interactive": (90, 365), "priv_level": "admin"}},
        {"tool": "EDR", "type": "UAC_BYPASS", "sev_range": (0.50, 0.75),
         "desc": "eventvwr.exe registry hijack UAC bypass technique detected",
         "features": {"technique": "T1548.002", "registry_mod": 1, "elevated": 1}},
        {"tool": "SIEM", "type": "KERBEROAST", "sev_range": (0.50, 0.78),
         "desc": "Excessive TGS requests for service accounts — Kerberoasting suspected",
         "features": {"tgs_requests": (10, 100), "unique_spns": (5, 50), "encryption": "RC4"}},
        {"tool": "EDR", "type": "TOKEN_MANIPULATION", "sev_range": (0.45, 0.72),
         "desc": "Process token impersonation to escalate from user to SYSTEM",
         "features": {"src_integrity": "medium", "dst_integrity": "system", "technique": "T1134"}},
    ],
    4: [  # Lateral Movement
        {"tool": "NDR", "type": "SMB_LATERAL", "sev_range": (0.50, 0.75),
         "desc": "SMB file copy to ADMIN$ share on remote host — lateral tool transfer",
         "features": {"dst_hosts": (2, 10), "files_copied": (1, 5), "admin_share": 1}},
        {"tool": "SIEM", "type": "RDP_LATERAL", "sev_range": (0.40, 0.65),
         "desc": "RDP session initiated from compromised host to domain controller",
         "features": {"src_host_risk": (0.6, 0.9), "dst_is_dc": 1, "session_duration_min": (5, 120)}},
        {"tool": "EDR", "type": "PSEXEC_EXEC", "sev_range": (0.55, 0.80),
         "desc": "PsExec remote service installation on target host",
         "features": {"remote_svc": 1, "named_pipe": 1, "dst_hosts": (1, 5)}},
        {"tool": "NDR", "type": "WMIC_LATERAL", "sev_range": (0.45, 0.70),
         "desc": "WMI remote process creation across multiple endpoints",
         "features": {"wmi_calls": (3, 20), "unique_targets": (2, 8), "process_created": "cmd.exe"}},
        {"tool": "EDR", "type": "PASS_THE_HASH", "sev_range": (0.55, 0.82),
         "desc": "NTLM authentication using hash-only credential — Pass-the-Hash",
         "features": {"auth_type": "NTLM", "logon_type": 9, "src_host_compromised": 1}},
    ],
    5: [  # Preparation / Defense Evasion
        {"tool": "EDR", "type": "VSS_DELETE", "sev_range": (0.70, 0.92),
         "desc": "Volume Shadow Copy deletion via vssadmin.exe — backup destruction",
         "features": {"cmd": "vssadmin delete shadows /all", "shadows_deleted": (1, 10), "technique": "T1490"}},
        {"tool": "EDR", "type": "AV_DISABLE", "sev_range": (0.65, 0.88),
         "desc": "Windows Defender real-time protection disabled via PowerShell",
         "features": {"defender_disabled": 1, "tamper_protection": 0, "technique": "T1562.001"}},
        {"tool": "SIEM", "type": "LOG_CLEAR", "sev_range": (0.60, 0.85),
         "desc": "Windows Security event logs cleared — anti-forensics activity",
         "features": {"logs_cleared": ["Security", "System"], "event_id": 1102, "technique": "T1070.001"}},
        {"tool": "NDR", "type": "DATA_EXFIL", "sev_range": (0.55, 0.80),
         "desc": "Large outbound data transfer to cloud storage endpoint",
         "features": {"bytes_out": (50000000, 500000000), "dst_reputation": (0.3, 0.6), "duration_min": (10, 120)}},
        {"tool": "EDR", "type": "BCDEDIT_MOD", "sev_range": (0.62, 0.85),
         "desc": "bcdedit.exe used to disable recovery mode — boot config tampered",
         "features": {"cmd": "bcdedit /set recoveryenabled No", "technique": "T1490", "elevated": 1}},
    ],
    6: [  # Pre-Encryption Staging
        {"tool": "EDR", "type": "RANSOMWARE_BINARY", "sev_range": (0.80, 0.98),
         "desc": "Suspicious unsigned executable with high entropy sections detected",
         "features": {"entropy": (7.5, 8.0), "signed": 0, "packed": 1, "file_writes": (100, 10000)}},
        {"tool": "NDR", "type": "C2_BEACON_RAPID", "sev_range": (0.70, 0.90),
         "desc": "C2 beacon interval dropped dramatically — command stage active",
         "features": {"interval_sec": (1, 10), "jitter_pct": (0, 5), "commands_recv": (5, 50)}},
        {"tool": "SIEM", "type": "MASS_FILE_RENAME", "sev_range": (0.85, 0.98),
         "desc": "Mass file rename operations detected — encryption may be starting",
         "features": {"files_renamed": (100, 5000), "extension_change": ".encrypted", "rate_per_sec": (10, 200)}},
        {"tool": "EDR", "type": "CRYPTO_API_CALL", "sev_range": (0.75, 0.95),
         "desc": "Bulk CryptEncrypt API calls from untrusted process",
         "features": {"api_calls": (500, 50000), "key_gen": 1, "algorithm": "AES-256"}},
        {"tool": "NDR", "type": "RANSOM_NOTE_DROP", "sev_range": (0.90, 0.99),
         "desc": "Text file creation matching known ransom note patterns on SMB shares",
         "features": {"note_files": (1, 20), "pattern_match": "README_DECRYPT", "shares_affected": (1, 10)}},
    ],
}

# ──────────────────────────────────────────────────────────────
# Host pool
# ──────────────────────────────────────────────────────────────
HOSTS = [
    "WS-FIN-001", "WS-FIN-002", "WS-HR-001", "WS-DEV-003",
    "WS-EXEC-001", "SRV-DC-01", "SRV-FILE-01", "SRV-WEB-02",
    "SRV-DB-01", "SRV-BACKUP-01", "WS-SALES-004", "WS-IT-002",
]

# Attack path: these hosts get progressively targeted
ATTACK_PATH_HOSTS = [
    "WS-FIN-002",    # Patient zero (phishing target)
    "WS-FIN-002",    # Recon from compromised workstation
    "SRV-DC-01",     # Priv esc targets domain controller
    "SRV-FILE-01",   # Lateral to file server
    "SRV-BACKUP-01", # Prepare by destroying backups
    "SRV-DB-01",     # Pre-encryption staging
]


def _resolve_feature_value(val):
    """Resolve a feature value — if it's a tuple, sample from range."""
    if isinstance(val, tuple):
        if isinstance(val[0], int):
            return random.randint(val[0], val[1])
        return round(random.uniform(val[0], val[1]), 4)
    if isinstance(val, list):
        return val  # keep lists as-is
    return val


def _generate_alert(template, timestamp, host, stage):
    """Generate a single alert from a template."""
    severity = round(random.uniform(*template["sev_range"]), 3)

    # Intentionally lower severity for some attack alerts (simulate low-confidence)
    if stage in (1, 2, 3) and random.random() < 0.35:
        severity = round(severity * random.uniform(0.3, 0.6), 3)

    features = {}
    for k, v in template["features"].items():
        features[k] = _resolve_feature_value(v)

    return {
        "timestamp": timestamp.isoformat(),
        "source_tool": template["tool"],
        "alert_type": template["type"],
        "severity": severity,
        "host": host,
        "description": template["desc"],
        "raw_features": json.dumps(features),
        "ground_truth_stage": stage,
    }


def generate_dataset(
    n_benign: int = 120,
    n_attack_per_stage: int = 18,
    attack_start_offset_min: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a complete synthetic SOC alert dataset.

    Parameters
    ----------
    n_benign : int
        Number of benign (stage-0) alerts sprinkled throughout the timeline.
    n_attack_per_stage : int
        Number of alerts per attack stage (1–6).
    attack_start_offset_min : int
        Minutes after baseline start when the attack begins.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Full alert dataset sorted by timestamp.
    """
    random.seed(seed)
    np.random.seed(seed)

    base_time = datetime(2025, 11, 15, 8, 0, 0)  # Simulated workday start
    total_window_min = 240  # 4-hour observation window

    alerts = []

    # ── Generate benign alerts spread across entire window ──
    for _ in range(n_benign):
        template = random.choice(ALERT_TEMPLATES[0])
        t = base_time + timedelta(minutes=random.uniform(0, total_window_min))
        host = random.choice(HOSTS)
        alerts.append(_generate_alert(template, t, host, stage=0))

    # ── Generate attack alerts across stages 1–6 ──
    stage_duration_min = 25  # Each stage spans ~25 minutes
    for stage in range(1, 7):
        stage_start = base_time + timedelta(
            minutes=attack_start_offset_min + (stage - 1) * stage_duration_min
        )
        primary_host = ATTACK_PATH_HOSTS[stage - 1]

        for i in range(n_attack_per_stage):
            template = random.choice(ALERT_TEMPLATES[stage])
            t = stage_start + timedelta(
                minutes=random.uniform(0, stage_duration_min)
            )
            # 70% on primary attack host, 30% on random hosts (noise/spread)
            if random.random() < 0.70:
                host = primary_host
            else:
                host = random.choice(HOSTS)

            alerts.append(_generate_alert(template, t, host, stage=stage))

    # ── Build DataFrame and sort by time ──
    df = pd.DataFrame(alerts)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.index.name = "alert_id"

    return df


def save_dataset(df: pd.DataFrame, path: str = "data/alerts.csv"):
    """Save generated dataset to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=True)
    print(f"[DATA GENERATOR] Saved {len(df)} alerts to {path}")
    return path


# ──────────────────────────────────────────────────────────────
# Standalone execution
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_dataset()
    save_dataset(df)
    print(f"\nDataset shape: {df.shape}")
    print(f"Stage distribution:\n{df['ground_truth_stage'].value_counts().sort_index()}")
    print(f"Tool distribution:\n{df['source_tool'].value_counts()}")
    print(f"Time range: {df['timestamp'].min()} → {df['timestamp'].max()}")
