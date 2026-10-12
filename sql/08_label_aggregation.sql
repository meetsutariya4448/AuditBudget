-- 08 label aggregation to source means: six binary contributions per source, means in {0, 1/6, ..., 1}
WITH src AS (
    SELECT t.source_id, p.partition, p.official_split,
           COUNT(*) AS n_labels,
           SUM(t.y_primary) AS k_primary,
           AVG(t.y_primary) AS y_mean_primary,
           SUM(t.y_nonimplicit) AS k_nonimplicit
    FROM reference_targets t JOIN partitions p USING (source_id)
    GROUP BY t.source_id, p.partition, p.official_split
)
SELECT official_split, partition,
       COUNT(*) AS n_sources,
       SUM(n_labels) AS n_labels,
       COUNT(*) FILTER (WHERE n_labels <> 6) AS sources_without_six_labels,
       COUNT(*) FILTER (WHERE abs(y_mean_primary * 6 - round(y_mean_primary * 6)) > 1e-12) AS non_sixth_means,
       SUM(k_primary) AS primary_positive,
       SUM(k_nonimplicit) AS nonimplicit_positive
FROM src
GROUP BY ALL
ORDER BY ALL;
