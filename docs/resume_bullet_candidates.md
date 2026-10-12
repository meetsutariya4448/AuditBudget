# Resume bullet candidates (not applied to any resume)

Evidence-backed candidates for the user's own review. Every number is in `evidence/claim_ledger.json` (results commit
`007fd61`). Tools are listed only where they were executed in this project.

1. Built a leakage-safe annotated-grounding classifier for 2,700 RAGTruth test responses (TF-IDF + logistic regression,
   content-grouped splits, calibration on held-out sources), reaching 0.421 test log loss vs 0.463 for a task × generator
   prior (paired bootstrap difference −0.042, 95% −0.053 to −0.031).
2. Evaluated finite-population prediction-assisted estimation in a 2,000-repetition benchmark replay: at 128 reviewed sources (768 labels)
   RMSE fell from 0.0209 to 0.0125 versus human-only sampling with 94.8% interval coverage; at 64 sources the gain was
   withheld because coverage (93.8%) failed a pre-registered 93% rule.
3. Showed that task stratification alone matched most of the gain (RMSE 0.0195 vs 0.0194 at 64 sources) and that an inverted
   score inflated error 2.805×; validated SRS, stratified, paired and weighted estimators by exhaustive enumeration and automated tests
   (Python, NumPy, pandas, scikit-learn, DuckDB SQL, pytest).

Do not claim annotation savings, production use or new human review.
