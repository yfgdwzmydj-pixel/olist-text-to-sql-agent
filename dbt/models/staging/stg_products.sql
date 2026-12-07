select
    products.product_id,
    coalesce(
        translations.product_category_name_english,
        products.product_category_name,
        'unknown'
    ) as category,
    products.product_category_name as category_portuguese,
    products.product_photos_qty as photos_count,
    products.product_weight_g as weight_g,
    products.product_length_cm as length_cm,
    products.product_height_cm as height_cm,
    products.product_width_cm as width_cm
from {{ source('raw', 'products') }} as products
left join {{ source('raw', 'product_category_name_translation') }} as translations
    on products.product_category_name = translations.product_category_name
