-- 02 membership: source x generator, exact whitelist of six distinct generator IDs, one official split per source
WITH per_source AS (
    SELECT source_id,
           COUNT(*) AS n_responses,
           COUNT(DISTINCT model) AS n_models,
           SUM(CASE WHEN model IN ('gpt-4-0613', 'gpt-3.5-turbo-0613', 'mistral-7B-instruct',
                                   'llama-2-7b-chat', 'llama-2-13b-chat', 'llama-2-70b-chat') THEN 1 ELSE 0 END) AS n_whitelisted,
           COUNT(DISTINCT split) AS n_splits
    FROM responses
    GROUP BY source_id
)
SELECT n_responses, n_models, n_whitelisted, n_splits, COUNT(*) AS n_sources
FROM per_source
GROUP BY ALL
ORDER BY ALL;
