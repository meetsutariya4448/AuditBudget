-- 04 split x task x generator response counts; each cell must equal the split x task source count
WITH src_counts AS (
    SELECT r.split, s.task_type, COUNT(DISTINCT s.source_id) AS n_sources
    FROM sources s JOIN (SELECT DISTINCT source_id, split FROM responses) r USING (source_id)
    GROUP BY ALL
)
SELECT r.split, s.task_type, r.model, COUNT(*) AS n_responses, c.n_sources,
       COUNT(*) = c.n_sources AS equals_source_count
FROM responses r
JOIN sources s USING (source_id)
JOIN src_counts c ON c.split = r.split AND c.task_type = s.task_type
GROUP BY r.split, s.task_type, r.model, c.n_sources
ORDER BY r.split, s.task_type, r.model;
