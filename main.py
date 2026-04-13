"""
SOC-AURA 2.0 — Main Pipeline Runner (CLI)
============================================
Orchestrates the full data-mining pipeline:
  1. Generate/load synthetic SOC alerts
  2. Ingest and normalize
  3. Temporal correlation
  4. Feature engineering
  5. ML clustering + anomaly detection
  6. Cross-tool disagreement detection
  7. LLM semantic reasoning
  8. Kill-chain classification
  9. Dempster-Shafer confidence quantification
 10. History persistence

Run: python main.py
"""

import sys
import os
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.data_generator import generate_dataset, save_dataset
from core.alert_ingestor import AlertIngestor
from core.temporal_correlator import TemporalCorrelator
from core.feature_engineer import FeatureEngineer
from core.ml_pipeline import MLPipeline
from core.disagreement_detector import DisagreementDetector
from core.llm_resolver import LLMResolver
from core.kill_chain_classifier import KillChainClassifier
from core.confidence_engine import ConfidenceEngine
from core.history_db import HistoryDB


def run_pipeline(regenerate_data: bool = False, api_key: str = None, n_benign: int = 120, n_attack_per_stage: int = 18):
    """
    Execute the full SOC-AURA 2.0 pipeline.

    Parameters
    ----------
    regenerate_data : bool
        If True, regenerate synthetic alert data even if it exists.
    api_key : str
        Google Gemini API key (optional).
    n_benign : int
        Number of benign noise alerts to generate.
    n_attack_per_stage : int
        Number of attack alerts to generate per kill-chain stage.

    Returns
    -------
    dict
        Complete pipeline results for dashboard consumption.
    """
    print("=" * 70)
    print("  SOC-AURA 2.0 - Ransomware Kill-Chain Reasoning System")
    print("  Data-Mining Driven Alert Correlation & LLM Reasoning")
    print("=" * 70)
    print()

    # -- Step 1: Generate/Load Data --
    print("-" * 50)
    print("STEP 1: Alert Data Generation")
    print("-" * 50)
    data_path = "data/alerts.csv"
    
    # Force regeneration if parameters differ from the defaults previously used
    is_custom_size = (n_benign != 120 or n_attack_per_stage != 18)
    
    if not os.path.exists(data_path) or regenerate_data or is_custom_size:
        df_raw = generate_dataset(n_benign=n_benign, n_attack_per_stage=n_attack_per_stage, seed=42)
        save_dataset(df_raw, data_path)
    else:
        print(f"[PIPELINE] Using existing data at {data_path}")
    print()

    # -- Step 2: Ingest & Normalize --
    print("-" * 50)
    print("STEP 2: Alert Ingestion & Normalization")
    print("-" * 50)
    ingestor = AlertIngestor(data_path)
    alerts_df = ingestor.ingest()
    alert_summary = ingestor.get_alert_summary()
    print()

    # -- Step 3: Temporal Correlation --
    print("-" * 50)
    print("STEP 3: Temporal Correlation (5-min sliding windows)")
    print("-" * 50)
    correlator = TemporalCorrelator(window_size_min=5)
    windows, co_occurrence, correlation_df = correlator.correlate(alerts_df)
    print()

    # -- Step 4: Feature Engineering --
    print("-" * 50)
    print("STEP 4: Feature Engineering")
    print("-" * 50)
    engineer = FeatureEngineer()
    feature_df = engineer.extract_window_features(windows, correlation_df)
    print()

    # -- Step 5: ML Pipeline --
    print("-" * 50)
    print("STEP 5: ML Pipeline (DBSCAN + Isolation Forest)")
    print("-" * 50)
    ml = MLPipeline(eps=1.2, min_samples=2, contamination=0.25)
    ml_results = ml.fit_predict(feature_df)
    top_features = ml.get_top_features(10)
    print()

    # -- Step 6: Disagreement Detection --
    print("-" * 50)
    print("STEP 6: Cross-Tool Disagreement Detection")
    print("-" * 50)
    disagreement = DisagreementDetector()
    ml_with_disagree = disagreement.detect(windows, ml_results)
    print()

    # -- Step 7: LLM Semantic Reasoning --
    print("-" * 50)
    print("STEP 7: LLM Semantic Reasoning")
    print("-" * 50)
    resolver = LLMResolver(api_key=api_key)
    llm_results = resolver.resolve_all(
        windows, ml_with_disagree, disagreement.disagreement_scores
    )
    print()

    # -- Step 8: Kill-Chain Classification --
    print("-" * 50)
    print("STEP 8: Kill-Chain Stage Classification")
    print("-" * 50)
    classifier = KillChainClassifier()
    timeline = classifier.classify(windows, llm_results, ml_with_disagree)
    threat_level = classifier.get_current_threat_level()
    print()

    # -- Step 9: Confidence Engine --
    print("-" * 50)
    print("STEP 9: Dempster-Shafer Confidence Quantification")
    print("-" * 50)
    confidence = ConfidenceEngine()
    belief_records = confidence.compute_belief_masses(timeline, ml_with_disagree)
    combined_assessment = confidence.get_combined_assessment()
    print()

    # -- Step 10: History Persistence --
    print("-" * 50)
    print("STEP 10: Saving to History Database")
    print("-" * 50)
    history = HistoryDB()

    # Count risk labels
    risk_counts = ml_with_disagree["risk_label"].value_counts()

    run_data = {
        "total_alerts": len(alerts_df),
        "total_windows": len(windows),
        "max_stage_reached": classifier.max_stage_reached,
        "max_stage_name": KillChainClassifier.STAGES[classifier.max_stage_reached]["name"],
        "threat_level": threat_level["level"],
        "overall_belief": combined_assessment.get("overall_belief", 0),
        "overall_uncertainty": combined_assessment.get("overall_uncertainty", 0),
        "overall_plausibility": combined_assessment.get("overall_plausibility", 0),
        "critical_windows": int(risk_counts.get("CRITICAL", 0)),
        "suspicious_windows": int(risk_counts.get("SUSPICIOUS", 0)),
        "normal_windows": int(risk_counts.get("NORMAL", 0)),
        "resolver_mode": resolver.get_mode(),
        "stage_distribution": classifier.get_stage_distribution(),
        "assessment": combined_assessment.get("assessment", ""),
    }
    run_id = history.save_run(run_data)
    history.save_stage_history(run_id, belief_records)
    print()

    # -- Final Summary --
    print("=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Alerts Processed:    {len(alerts_df)}")
    print(f"  Time Windows:        {len(windows)}")
    print(f"  Max Kill-Chain Stage: {classifier.max_stage_reached} ({KillChainClassifier.STAGES[classifier.max_stage_reached]['name']})")
    print(f"  Threat Level:        {threat_level['level']}")
    print(f"  Overall Belief:      {combined_assessment.get('overall_belief', 0):.1%}")
    print(f"  Overall Uncertainty: {combined_assessment.get('overall_uncertainty', 0):.1%}")
    print(f"  Resolver Mode:       {resolver.get_mode()}")
    print(f"  History Run:         #{run_id}")
    print("=" * 70)

    # -- Return all results for dashboard --
    return {
        "alerts_df": alerts_df,
        "alert_summary": alert_summary,
        "windows": windows,
        "co_occurrence": co_occurrence,
        "correlation_df": correlation_df,
        "feature_df": feature_df,
        "ml_results": ml_with_disagree,
        "top_features": top_features,
        "disagreement": disagreement,
        "llm_results": llm_results,
        "timeline": timeline,
        "threat_level": threat_level,
        "belief_records": belief_records,
        "combined_assessment": combined_assessment,
        "classifier": classifier,
        "resolver_mode": resolver.get_mode(),
        "history": history,
        "run_id": run_id,
        # Cross-validation and ML metrics
        "cv_results": ml.get_cv_results_summary(),
        "classification_metrics": ml.get_classification_metrics(),
        "confusion_matrix": ml.get_confusion_matrix(),
        "best_model_name": ml.get_best_model_name(),
    }


if __name__ == "__main__":
    results = run_pipeline(regenerate_data=True)
    print("\nPipeline results saved. Launch dashboard with: streamlit run app.py")
