# Retraining Trigger Policy & Hidden Technical Debt Analysis (Lab 10)

**Student:** Emir Shadybekov (Album: 73429)  
**Service:** Fashion-MNIST Edge Inference API (`Lab_10/app.py`)  

## 1. Automated Retraining Trigger Policy

Model retraining and staging redeployment are triggered automatically when **either** of the following production conditions is breached:

1. **Sustained Covariate Drift Alert (3 Consecutive Days):**  
   Daily batch evaluation over `Lab_10/logs/requests.jsonl` triggers a drift alert whenever the two-sample Kolmogorov-Smirnov test yields **$p < 0.01$** OR Population Stability Index exceeds **$\text{PSI} > 0.20$** relative to the training baseline distribution. If drift alerts persist across **3 consecutive 24-hour windows**, the pipeline flags a sustained distribution shift and schedules retraining on newly curated, human-verified production samples. (Transient 1-day spikes trigger human inspection rather than immediate retraining to avoid chasing temporary noise.)

2. **Model Performance Degradation (> 5% Accuracy Drop):**  
   When delayed ground-truth labels arrive from downstream user/auditor feedback, weekly shadow evaluation computes rolling top-1 accuracy. If live accuracy drops by **more than $5.0$ percentage points** below the validated baseline recorded in `project/metrics.json` (or fails the CI regression threshold `lab8_acc - 0.02`), the active model is flagged for immediate retraining, recalibration, and canary rollback if available.

## 2. Two Sources of Hidden Technical Debt (Sculley et al. / Reddi Ch. 13)

1. **Training-Serving Skew in Input Normalization:**  
   The model relies on hard-coded dataset normalization constants ($\mu = 0.2860, \sigma = 0.3530$) applied offline during training and expected from upstream API clients calling `/predict`. Any undocumented change in upstream camera exposure, scaling convention (`[0, 255]` vs. `[0, 1]`), or preprocessing library version silently degrades accuracy without raising runtime exceptions unless guarded by strict schema validation and distribution monitoring.

2. **Feedback-Loop & Delayed-Label Pipeline Debt:**  
   Online inference logs (`logs/requests.jsonl`) record predictions, confidence scores, and input hashes immediately, but true ground-truth apparel labels are decoupled and unavailable at request time. Without an automated human-labeling and join pipeline linking `input_hash` to verified ground truth, covariate drift (`KS`/`PSI`) acts only as a proxy for concept drift, masking silent accuracy decay on novel apparel categories.
