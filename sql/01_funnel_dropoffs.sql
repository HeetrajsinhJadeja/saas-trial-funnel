WITH stage_flags AS (
    SELECT
        u.user_id,
        u.acquisition_ch,
        MAX(CASE WHEN e.event_name = 'onboarding_complete' THEN 1 ELSE 0 END) AS did_onboard,
        MAX(CASE WHEN e.event_name = 'core_action' THEN 1 ELSE 0 END)         AS did_activate,
        MAX(CASE WHEN e.event_name = 'billing_view' THEN 1 ELSE 0 END)        AS viewed_billing,
        COALESCE(s.is_paid, 0)                                                AS is_paid
    FROM users u
    LEFT JOIN events e ON u.user_id = e.user_id
    LEFT JOIN subscriptions s ON u.user_id = s.user_id
    GROUP BY u.user_id, u.acquisition_ch, s.is_paid
)
SELECT
    acquisition_ch,
    COUNT(*)                                          AS total_signups,
    ROUND(100.0 * SUM(did_onboard) / COUNT(*), 2)     AS onboard_pct,
    ROUND(100.0 * SUM(did_activate) / COUNT(*), 2)    AS activate_pct,
    ROUND(100.0 * SUM(viewed_billing) / COUNT(*), 2)  AS billing_view_pct,
    ROUND(100.0 * SUM(is_paid) / COUNT(*), 2)         AS paid_conv_pct
FROM stage_flags
GROUP BY acquisition_ch
ORDER BY paid_conv_pct DESC;