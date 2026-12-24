<!-- Generated from docs/RESUME.template.md by `make docs`. Every number comes from reports/. -->

# Resume material: Loan Approval Predictor

## Title and tech stack

**Loan Approval Predictor: calibrated, cost-aware credit-risk model with SHAP explanations and a fairness audit**

Python · scikit-learn · LightGBM · imbalanced-learn · Optuna · MLflow · SHAP · Fairlearn · FastAPI · Pydantic · Streamlit · Docker · GitHub Actions · pytest · ruff

Live demo: https://loan-approval-predictor-8p7kwsfdj5l8wbymj9y3nx.streamlit.app/ · Code: https://github.com/Aditya4860/Loan-Approval-Predictor

## Resume bullets

- Rebuilt a loan-approval model on synthetic data (3,999 training and 1,000 held-out applicants) as a leak-free scikit-learn pipeline, comparing 3 model families × 4 imbalance strategies with stratified 5-fold CV and Optuna; the selected LightGBM reached held-out ROC-AUC 0.925 and PR-AUC 0.751, within 0.013 PR-AUC of the best achievable on this data.
- Calibrated probabilities (out-of-fold Brier 0.084 → 0.073) and set the approval threshold from a 5:1 cost matrix, cutting expected cost per applicant by 37% against the original model on the same test set (paired 95% CI of the change -0.211 to -0.069) and raising the share of risky applicants caught from 63% to 90%.
- Served every prediction with its top 3 SHAP reasons through a FastAPI service with Pydantic validation and a Streamlit app (single, batch and what-if modes), at 57 ms median latency on a laptop, explanations included. Rejections come with the smallest changes the applicant controls that the model would approve, and a downloadable decision letter. Each prediction flags inputs outside the training range, and each batch reports input drift as a PSI per input.
- Audited approval and error rates across 5 applicant attributes with Fairlearn, bootstrap intervals, permutation tests and Holm correction; shipped with 357 pytest tests (95% line coverage), GitHub Actions CI, a non-root Docker image and MLflow experiment tracking.

## 30-second pitch

"I took a basic loan-approval project and rebuilt it the way a lender would need it. The audit found test data leaking into training and a units bug in the risk ratios, so I rebuilt everything as one scikit-learn pipeline, compared three model families with cross-validation and picked LightGBM. The key idea is that approving a bad loan costs far more than rejecting a good one, so I calibrated the probabilities and chose the threshold that minimises expected cost. On the same held-out applicants that cut expected cost by 37% and caught 90% of risky applicants instead of 63%, at the price of lower accuracy, which I can explain. Every decision comes with plain-language SHAP reasons, it runs as an API and a web app, and I audited fairness with proper significance tests. The data is synthetic, so I also measured the best score any model could reach: mine is within 0.009 ROC-AUC of it."

## Interview questions and answers

**1. Your accuracy went down. Why is the new model better?**
Accuracy fell from 89.2% to 83.7% because the model now rejects borderline applicants on purpose. A false approval costs five times a false rejection, so the right target is expected cost, and that fell from 0.368 to 0.231 per applicant. Approving everyone would score 82.4% accuracy and cost 0.88, so accuracy rewards the wrong behaviour on imbalanced data.

**2. How did you choose the decision threshold?**
With calibrated probabilities, rejecting is cheaper whenever risk exceeds C_FR / (C_FR + C_FA) = 0.167. I also scanned thresholds on out-of-fold training predictions and picked the cost minimum, 0.18. The two agree closely (0.221 vs 0.223 expected cost), which also checks that the calibration works. The test set played no part.

**3. Why select models on PR-AUC?**
Only 17.6% of applicants are high risk. PR-AUC focuses on how well the model ranks that minority and does not depend on a threshold, which is chosen later from costs. ROC-AUC can look good while precision on the minority is poor, and accuracy can be maximised by approving everyone.

**4. What leakage did you find?**
The original code imputed missing values with medians and modes computed on all rows before the split, so test rows influenced training. The deployed predictor also had no imputation, so a missing value crashed it. I moved cleaning, imputation, feature engineering and encoding into one scikit-learn Pipeline fitted on training folds only and saved with the model, so training and serving run the same code.

**5. How did you handle class imbalance?**
I compared no handling, class weights, random oversampling and SMOTE for each model, inside the pipeline so resampling only touches training folds. The spread between strategies was at most 0.028 PR-AUC, smaller than the fold-to-fold noise, so I kept each model's best but said plainly that the choice barely matters. Resampling distorts probabilities, which calibration then corrects.

**6. Why calibrate, and why isotonic rather than Platt scaling?**
The threshold is a probability, so the probabilities must be calibrated. I fixed Brier score as the criterion before looking: isotonic scored 0.0733 and Platt 0.0742. Platt had the better log loss, and isotonic produces step-shaped probabilities, including exact 0 and 1, which I list as a limitation.

**7. How do you know you did not overfit to cross-validation while tuning?**
Four safeguards. The one-standard-error rule keeps the simplest model within noise of the best. Tuned parameters are kept only if they beat the defaults. I re-scored both finalists on 5 new shuffles of the training folds, and LightGBM led in 5 of them. And the test set was scored once, after every choice was fixed: test PR-AUC is 0.751 against 0.759 on pooled out-of-fold training predictions.

**8. What is the noise ceiling and why does it matter?**
Because the data is synthetic, I know the rule that generated the labels, so I scored the true rule on the same test applicants: ROC-AUC 0.935, PR-AUC 0.764. The model reaches 0.925 and 0.751, so the remaining errors are mostly label noise and more tuning would chase noise. With real data you cannot compute this, but you can estimate it with repeated labels or by comparing against a strong ensemble.

**9. How do the explanations work, and what are their limits?**
SHAP TreeExplainer computes each input's contribution to the base model's log-odds, and I sum one-hot columns back to the original field. Isotonic calibration is monotone, so the direction of each reason holds for the final probability. Credit history dominates globally (mean |SHAP| 1.28). Reasons describe the model, not causes: in this data a 5% debt-to-income ratio raises risk because the generator's affordability rule has a unit error, and the model learned that faithfully.

**10. What did the fairness audit find?**
I compared approval rate, true positive rate and false positive rate across groups, with Holm correction across 15 tests. Gaps that survived correction on the test set: none. On out-of-fold training predictions, with four times the sample: Education TPR. There, good non-graduates were approved more often than good graduates (87.4% vs 82.0%) while approval rates were nearly equal. That is the base-rate trade-off: demographic parity and equal opportunity cannot both hold, and choosing between them is a policy decision.

**11. Why not just drop the sensitive attributes?**
I tested it. Retraining without education, employment or property area lowered PR-AUC (for education, 95% CI of the change -0.028 to -0.004). Approval gaps that changed beyond noise: none. In this synthetic data no other input predicts those attributes, but in real data location, income and education are correlated, so dropping a column often hides a gap without removing it.

**12. How would you run this in production?**
Part of it is built. The API is containerised with health checks and input validation, and CI starts the containers and replays saved cases over HTTP. Each prediction flags inputs outside the training range, and each batch reports input drift as a PSI per input. I checked the drift measure with a positive control: tripling every loan gives a PSI of 4.9 on loan amount, while the untouched held-out set peaks at 0.013. Next I would log every request and decision, alert on drift, and track calibration and approval rates per group. Calibration has to wait for outcomes, which arrive months after the decision. New models would run in shadow mode first, and I would revisit the cost matrix with the business, since every threshold and cost figure depends on it.
