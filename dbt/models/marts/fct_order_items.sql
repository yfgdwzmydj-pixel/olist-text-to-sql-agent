select
    items.order_id || '-' || items.order_item_id as order_item_key,
    items.order_id,
    items.order_item_id,
    items.product_id,
    items.seller_id,
    orders.customer_id,
    orders.order_status,
    orders.purchased_at,
    items.price,
    items.freight_value
from {{ ref('stg_order_items') }} as items
inner join {{ ref('stg_orders') }} as orders on items.order_id = orders.order_id
