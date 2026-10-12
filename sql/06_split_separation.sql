-- 06 split separation: no source or content component in more than one partition; no official-test source in development
WITH comp AS (
    SELECT component_id,
           COUNT(DISTINCT partition) FILTER (WHERE partition IN ('fit', 'tune', 'calibration')) AS n_partitions,
           COUNT(DISTINCT official_split) AS n_official
    FROM partitions GROUP BY component_id
)
SELECT 'sources in >1 partition' AS check_name,
       (SELECT COUNT(*) FROM (SELECT source_id FROM partitions GROUP BY source_id HAVING COUNT(DISTINCT partition) > 1)) AS violations
UNION ALL SELECT 'components in >1 development partition', (SELECT COUNT(*) FROM comp WHERE n_partitions > 1)
UNION ALL SELECT 'official-test sources in development partitions',
       (SELECT COUNT(*) FROM partitions WHERE official_split = 'test' AND partition IN ('fit', 'tune', 'calibration'))
UNION ALL SELECT 'official-train sources labelled test',
       (SELECT COUNT(*) FROM partitions WHERE official_split = 'train' AND partition = 'test')
UNION ALL SELECT 'development sources in components linked to test',
       (SELECT COUNT(*) FROM partitions p JOIN comp c USING (component_id) WHERE c.n_official > 1 AND p.partition IN ('fit', 'tune', 'calibration'))
UNION ALL SELECT 'responses whose source partition is missing',
       (SELECT COUNT(*) FROM responses r WHERE NOT EXISTS (SELECT 1 FROM partitions p WHERE p.source_id = r.source_id))
UNION ALL SELECT 'sources with responses split across partitions',
       (SELECT COUNT(*) FROM (SELECT r.source_id FROM responses r JOIN partitions p USING (source_id) GROUP BY r.source_id HAVING COUNT(DISTINCT p.partition) > 1));
