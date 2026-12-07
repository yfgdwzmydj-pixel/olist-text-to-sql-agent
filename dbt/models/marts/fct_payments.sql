select
    order_id || '-' || payment_sequential as payment_key,
    *
from {{ ref('stg_order_payments') }}
