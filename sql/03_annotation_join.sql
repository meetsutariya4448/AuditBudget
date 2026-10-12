-- 03 annotation join: LEFT JOIN of pre-aggregated spans keeps one row per response (zero-span rows retained).
-- naive_join_rows shows how many rows a direct span join would have produced (the multiplication we avoid).
WITH span_agg AS (
    SELECT response_id,
           COUNT(*) AS n_spans,
           SUM(CASE WHEN NOT implicit_true THEN 1 ELSE 0 END) AS n_nonimplicit
    FROM annotations
    GROUP BY response_id
), joined AS (
    SELECT r.response_id, r.split,
           COALESCE(a.n_spans, 0) AS n_spans,
           COALESCE(a.n_nonimplicit, 0) AS n_nonimplicit
    FROM responses r
    LEFT JOIN span_agg a USING (response_id)
)
SELECT split,
       COUNT(*) AS joined_rows,
       COUNT(DISTINCT response_id) AS distinct_responses,
       SUM(CASE WHEN n_spans > 0 THEN 1 ELSE 0 END) AS primary_positive,
       SUM(CASE WHEN n_nonimplicit > 0 THEN 1 ELSE 0 END) AS nonimplicit_positive,
       SUM(n_spans) AS total_spans,
       SUM(GREATEST(n_spans, 1)) AS naive_join_rows
FROM joined
GROUP BY split
ORDER BY split;
