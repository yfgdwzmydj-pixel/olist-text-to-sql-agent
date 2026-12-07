with item_totals as (
    select
        order_id,
        count(*) as item_count,
        sum(price) as items_total,
        sum(freight_value) as freight_total
    from {{ ref('stg_order_items') }}
    group by order_id
),

payment_totals as (
    select order_id, sum(payment_value) as payment_total
    from {{ ref('stg_order_payments') }}
    group by order_id
),

review_scores as (
    select order_id, avg(review_score) as review_score
    from {{ ref('stg_order_reviews') }}
    group by order_id
)

select
    orders.order_id,
    orders.customer_id,
    customers.customer_unique_id,
    orders.order_status,
    orders.purchased_at,
    orders.approved_at,
    orders.delivered_to_carrier_at,
    orders.delivered_to_customer_at,
    orders.estimated_delivery_at,
    coalesce(item_totals.item_count, 0) as item_count,
    coalesce(item_totals.items_total, 0) as items_total,
    coalesce(item_totals.freight_total, 0) as freight_total,
    coalesce(item_totals.items_total, 0) + coalesce(item_totals.freight_total, 0) as order_total,
    payment_totals.payment_total,
    date_diff('day', orders.purchased_at, orders.delivered_to_customer_at) as delivery_days,
    case
        when orders.delivered_to_customer_at is null then null
        else orders.delivered_to_customer_at::date <= orders.estimated_delivery_at::date
    end as is_delivered_on_time,
    review_scores.review_score
from {{ ref('stg_orders') }} as orders
inner join {{ ref('stg_customers') }} as customers on orders.customer_id = customers.customer_id
left join item_totals on orders.order_id = item_totals.order_id
left join payment_totals on orders.order_id = payment_totals.order_id
left join review_scores on orders.order_id = review_scores.order_id
