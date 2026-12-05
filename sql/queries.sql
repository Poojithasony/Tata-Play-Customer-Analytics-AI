-- Query 1 — Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count
FROM subscribers s
INNER JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- Query 2 — Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Query 3 — Spending rankings within each city

WITH subscriber_spending AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_spending
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_spending,
    RANK() OVER (
        PARTITION BY city ORDER BY total_spending DESC
    ) AS spending_rank,
    DENSE_RANK() OVER (
        PARTITION BY city ORDER BY total_spending DESC
    ) AS dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city ORDER BY total_spending DESC, subscriber_id
    ) AS row_number
FROM subscriber_spending
ORDER BY city, spending_rank, subscriber_id;

-- Query 4 — Running recharge total for TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        PARTITION BY subscriber_id
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
   AND status = 'success'
ORDER BY recharge_date, recharge_id;
