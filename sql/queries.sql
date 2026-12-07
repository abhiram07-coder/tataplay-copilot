-- Tata Play Copilot, Part A queries. Each query starts with a "-- name:" line; part_a.py runs them in order.
-- Only successful recharges are used unless stated otherwise.

-- name: Q1_revenue_by_plan
SELECT p.plan_name,
       SUM(r.amount_inr)               AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)     AS avg_recharge_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- name: Q2_never_recharged
SELECT s.subscriber_id, s.tenure_months, s.plan_id, s.city
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- name: Q3_rank_within_city
WITH totals AS (
    SELECT s.subscriber_id, s.city, SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT city, subscriber_id, total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                 AS rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                 AS dense_rnk,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id)  AS row_num
FROM totals
ORDER BY city, row_num;

-- name: Q4_running_total_TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;
