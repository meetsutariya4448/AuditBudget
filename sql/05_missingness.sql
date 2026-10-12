-- 05 missingness: blanks/nulls per field and quality/flag categories
SELECT 'responses.response_text blank' AS field, COUNT(*) FILTER (WHERE response_text IS NULL OR length(trim(response_text)) = 0) AS n FROM responses
UNION ALL SELECT 'responses.temperature null', COUNT(*) FILTER (WHERE temperature IS NULL) FROM responses
UNION ALL SELECT 'sources.context_text blank', COUNT(*) FILTER (WHERE context_text IS NULL OR length(trim(context_text)) = 0) FROM sources
UNION ALL SELECT 'sources.question_text blank (QA)', COUNT(*) FILTER (WHERE task_type = 'QA' AND length(trim(question_text)) = 0) FROM sources
UNION ALL SELECT 'sources.structured null-like fields (Data2txt/QA)', SUM(n_null_structured_fields) FROM sources
UNION ALL SELECT 'annotations.meta null', COUNT(*) FILTER (WHERE meta IS NULL) FROM annotations
UNION ALL SELECT 'annotations.implicit_true flag missing', COUNT(*) FILTER (WHERE implicit_flag_missing) FROM annotations
UNION ALL SELECT 'annotations.due_to_null flag missing', COUNT(*) FILTER (WHERE null_flag_missing) FROM annotations
UNION ALL SELECT 'annotations.implicit_true', COUNT(*) FILTER (WHERE implicit_true) FROM annotations
UNION ALL SELECT 'annotations.due_to_null', COUNT(*) FILTER (WHERE due_to_null) FROM annotations
UNION ALL SELECT 'quality=' || quality, COUNT(*) FROM responses GROUP BY quality
UNION ALL SELECT 'label_type=' || label_type, COUNT(*) FROM annotations GROUP BY label_type
ORDER BY field;
