-- 01 grain: primary keys and conflicting keys (duplicates counted explicitly, not only totals)
SELECT 'sources' AS tbl, COUNT(*) AS n_rows, COUNT(DISTINCT source_id) AS n_keys,
       COUNT(*) - COUNT(DISTINCT source_id) AS duplicate_keys
FROM sources
UNION ALL
SELECT 'responses', COUNT(*), COUNT(DISTINCT response_id), COUNT(*) - COUNT(DISTINCT response_id)
FROM responses
UNION ALL
SELECT 'response_source_model', COUNT(*), COUNT(DISTINCT source_id || '|' || model),
       COUNT(*) - COUNT(DISTINCT source_id || '|' || model)
FROM responses
UNION ALL
SELECT 'annotations', COUNT(*), COUNT(DISTINCT response_id || '|' || CAST(span_index AS VARCHAR)),
       COUNT(*) - COUNT(DISTINCT response_id || '|' || CAST(span_index AS VARCHAR))
FROM annotations
UNION ALL
SELECT 'responses_missing_source', COUNT(*), NULL, NULL
FROM responses r WHERE NOT EXISTS (SELECT 1 FROM sources s WHERE s.source_id = r.source_id)
UNION ALL
SELECT 'sources_without_responses', COUNT(*), NULL, NULL
FROM sources s WHERE NOT EXISTS (SELECT 1 FROM responses r WHERE r.source_id = s.source_id)
UNION ALL
SELECT 'annotations_missing_response', COUNT(*), NULL, NULL
FROM annotations a WHERE NOT EXISTS (SELECT 1 FROM responses r WHERE r.response_id = a.response_id);
