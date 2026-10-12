-- 09 label reconciliation: primary >= non-implicit in every cell; quality is cross-tabulated, never merged into labels
SELECT r.split, s.task_type, r.model,
       COUNT(*) AS n,
       SUM(t.y_primary) AS primary_positive,
       SUM(t.y_nonimplicit) AS nonimplicit_positive,
       SUM(t.y_primary) >= SUM(t.y_nonimplicit) AS primary_ge_nonimplicit,
       COUNT(*) FILTER (WHERE r.quality = 'good') AS good,
       COUNT(*) FILTER (WHERE r.quality = 'truncated') AS truncated,
       COUNT(*) FILTER (WHERE r.quality = 'incorrect_refusal') AS incorrect_refusal,
       SUM(t.y_primary) FILTER (WHERE r.quality <> 'good') AS primary_positive_non_good
FROM reference_targets t
JOIN responses r USING (response_id)
JOIN sources s ON s.source_id = r.source_id
GROUP BY r.split, s.task_type, r.model
ORDER BY r.split, s.task_type, r.model;
