WITH user_cohort AS (
    SELECT
        user_id,
        strftime('%Y-W%W', signup_date) AS cohort_week,
        DATE(signup_date)               AS signup_dt
    FROM users
),
active_days AS (
    SELECT DISTINCT
        uc.cohort_week,
        uc.user_id,
        CAST((julianday(DATE(e.event_ts)) - julianday(uc.signup_dt)) AS INTEGER) AS day_offset
    FROM user_cohort uc
    JOIN events e ON uc.user_id = e.user_id
    WHERE julianday(DATE(e.event_ts)) >= julianday(uc.signup_dt)
),
cohort_sizes AS (
    SELECT cohort_week, COUNT(*) AS cohort_users
    FROM user_cohort
    GROUP BY cohort_week
)
SELECT
    ad.cohort_week,
    cs.cohort_users,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN ad.day_offset = 0 THEN ad.user_id END) / cs.cohort_users, 1) AS d0_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN ad.day_offset BETWEEN 1 AND 3 THEN ad.user_id END) / cs.cohort_users, 1) AS d1_d3_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN ad.day_offset BETWEEN 4 AND 7 THEN ad.user_id END) / cs.cohort_users, 1) AS d4_d7_pct,
    ROUND(100.0 * COUNT(DISTINCT CASE WHEN ad.day_offset BETWEEN 8 AND 14 THEN ad.user_id END) / cs.cohort_users, 1) AS d8_d14_pct
FROM active_days ad
JOIN cohort_sizes cs ON ad.cohort_week = cs.cohort_week
GROUP BY ad.cohort_week, cs.cohort_users
ORDER BY ad.cohort_week;