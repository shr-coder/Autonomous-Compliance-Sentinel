# Pseudo Model Card: Autonomous Compliance Sentinel

## 1. Model Identity

- System name: Autonomous Compliance Sentinel
- Version: 1.4 (March 2026)
- Card type: Pseudo model card (academic governance documentation)
- Owner: Project team (Responsible AI and Compliance)
- Primary deployed model: Logistic Regression + TF-IDF
- Comparator model (research benchmark): DistilBERT

## 2. Intended Purpose

This system estimates compliance risk signals in internal project proposal text.
It is a decision-support and prioritization tool, not an autonomous decision authority.

- Input: proposal text (`clean_text` / `proposal`)
- Outputs:
  - risk probability `p(non_compliant)`
  - risk label (`Low Risk`, `Moderate Risk`, `High Risk`)
  - recommended action (`Auto Approve`, `Human Review Required`, `Escalate to Compliance`)

## 3. Intended Users and Operational Context

- Intended users: compliance officers, governance analysts, internal audit stakeholders
- Environment: internal governance workflow and dashboard-based triage
- Decision policy: human reviewers retain final authority for consequential outcomes

## 4. Scope and Boundaries

### In Scope

- Early-stage proposal screening and triage
- Prioritization of manual compliance review queues
- Governance reporting, alerting, and monitoring

### Out of Scope

- Fully automated final approval/rejection for high-impact decisions
- Final legal or regulatory judgment without human review
- Use on unvalidated domains/languages without re-evaluation

## 5. Data Summary

### Data Sources

- Synthetic proposal generation + Jira-derived project records
- Main files:
  - `data/proposals_preprocessed.csv`
  - `data/model_predictions.csv`
  - `data/jira_raw.csv`

### Relevant Features

- Core text: `clean_text`, `proposal`
- Labels: `label`, `label_encoded`
- Slice variable: `project_group`

### Preprocessing

- text normalization and cleanup
- TF-IDF feature extraction
- reproducible seed control and deterministic split settings

## 6. Model Selection Rationale

Two model families were evaluated (Logistic Regression, DistilBERT).
Logistic Regression was selected for deployment because it showed:

- stronger observed project performance
- lower operational complexity
- clearer explainability and auditability for governance review

## 7. Performance Snapshot (Run-Specific)

Values below are project-run snapshots and should not be treated as universal guarantees.

- Logistic Regression weighted F1 (from `data/model_predictions.csv`): `0.9100`
- DistilBERT weighted F1 (benchmark run): approximately `0.8900`
- Confusion matrix snapshot (same Logistic Regression run):
  - TN: `89`
  - FP: `8`
  - FN: `10`
  - TP: `93`
- Automated test coverage (`pytest --maxfail=1`): `87%`

Interpretation:

- overall held-out performance is strong
- false negatives are governance-critical and require ongoing monitoring
- current snapshot reflects a more conservative, reproducible estimate than prior placeholder values

## 8. Threshold and Decision Policy

The system uses governance thresholds beyond a fixed `0.5` classifier cutoff.

- Cost framing in analysis: FP cost = `1`, FN cost = `5`
- Operational policy:
  - `High Risk` -> escalate
  - `Moderate Risk` -> mandatory human review
  - `Low Risk` -> lower-touch approval path

Risk trade-off note:

- False negative risk: a genuinely risky proposal classified as compliant can allow a harmful AI initiative to pass internal review.
- False positive risk: a safe proposal incorrectly flagged as risky increases manual review load and can reduce user trust in the system.
- Threshold selection controls this trade-off. Lower thresholds usually reduce false negatives but increase false positives; higher thresholds usually do the opposite.
- The threshold sweep analysis in the notebook is used to select an operating point that balances governance safety and review capacity.

## 9. Calibration and Reliability

Calibration quality is evaluated because probability outputs drive policy actions.

- Metrics: Brier score, log loss, ECE, calibration curves
- Observed behavior: mid-probability ranges are less stable than extremes
- Recommended hardening: post-hoc calibration (Platt scaling or isotonic regression)

## 10. Explainability and Transparency

Implemented explainability methods:

- global explanations via model coefficients
- global/local explanations via SHAP
- user-facing score, risk tier, and recommendation transparency in app/notebook outputs

Governance value:

- traceable rationale for flagged records
- improved reviewer trust and audit defensibility

## 11. Fairness Considerations

Fairness was evaluated across subgroup slices.

- Metrics: PPR, TPR, FPR, FNR, SPD/EOD-style gap checks
- Goal: detect disparity in positive flags and error distributions

Interpretation summary:

- In the current analysis, disparities are relatively small across region-style slices but can be larger across domain-style slices.
- A plausible reason is that some domains are inherently associated with higher-risk AI use cases (for example, biometric identification or law-enforcement-adjacent workflows), which can shift base rates and observed error patterns.
- Because this dataset is synthetic, these fairness results should be interpreted primarily as a demonstration of fairness evaluation methodology, not as direct evidence of real-world deployment bias.

Limitations:

- subgroup columns are proxies, not protected-attribute ground truth
- synthetic data may underrepresent real-world edge cases
- fairness can shift after retraining and domain drift

## 12. Robustness and Misuse Risk

Stress tests included adversarial perturbation patterns:

- spacing and punctuation perturbations
- wording/synonym shifts
- intent-hiding phrasing

Observed risk:

- score drift and potential misses under perturbed input

Current mitigations:

- preprocessing normalization
- red-flag keyword detection in parallel with model scoring
- escalation and human review for uncertain/high-risk cases

## 13. Regulatory and Governance Positioning

### EU AI Act Framing (Project Interpretation)

This prototype is treated as a high-accountability governance system in process design.
In project documentation, it is framed as a Limited Risk support system with strong oversight controls.

### Human Oversight and Accountability

- model output is advisory, not determinative
- final compliance decisions remain human-owned
- escalation paths are explicit in workflow
- decisions and alerts are logged for auditability

## 14. Monitoring and Incident Triggers

### Operational Logs

- `data/logs/compliance_decisions_log.csv`
- `data/logs/analyzed_records_log.csv`
- `data/logs/agent_alerts_log.csv`

### Monitored Indicators

- escalation rate trend
- false-negative proxy trend
- calibration drift (ECE/Brier)
- subgroup disparity drift
- model-human disagreement rate

### Trigger Examples

- sudden high-risk alert spikes
- sustained FN-proxy increase above tolerance
- material fairness or calibration degradation

## 15. Risk Management and Incident Response

- trigger targeted manual audits when alert behavior shifts
- tighten/disable lower-touch approval pathways if FN proxy worsens
- recalibrate thresholds and retrain with newly reviewed examples
- record threshold and policy updates in release notes

## 16. Ethical and Practical Limitations

- not a substitute for legal/compliance expertise
- sensitive to data quality and label assumptions
- may miss nuanced, context-dependent harms
- requires periodic retraining and governance review cycles

## 17. Reproducibility and Artifacts

- Notebook: `notebooks/Autonomous_Compliance_Sentinel_Final.ipynb`
- App: `app.py`
- Monitor: `agent_monitor.py`
- Model: `models/logistic_model.pkl`
- Vectorizer: `models/tfidf_vectorizer.pkl`
- Tests: `tests/test_compliance_agent.py`
- Dependencies: `requirements.txt`

## 18. Change Log (Pseudo)

- Updated to version 1.4 with refreshed run-specific performance values
- Replaced placeholder performance snapshot with measured values from current artifacts
- Added current reproducibility test coverage reference
- Harmonized terminology with notebook (`Moderate Risk`, `Human Review Required`)
- Added explicit calibration and incident-trigger sections
- Updated artifact references to current repository structure
