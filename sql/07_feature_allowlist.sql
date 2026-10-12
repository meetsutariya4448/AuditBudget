-- 07 feature allowlist: columns of the feature-only view that are not allowlisted or are explicitly forbidden
SELECT column_name,
       column_name IN (SELECT name FROM allowlist) AS allowlisted,
       column_name IN (SELECT name FROM forbidden) AS forbidden
FROM information_schema.columns
WHERE table_name = 'feature_view'
ORDER BY ordinal_position;
