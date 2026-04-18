-- lightweight history extract, one row per shipment, minimal cols.
-- used for as-of-date phone / entity / supplier-pincode aggregates.
-- export in 3 chunks because sql clients cap at 1m rows.
-- drop as:
--   data/raw/history_2020_2021.csv
--   data/raw/history_2022_2023.csv
--   data/raw/history_2024_2026.csv

-- chunk 1: 2020-2021
SELECT
    s.shipment_no, s.shipment_date, s.tracking_status,
    s.from_pincode, s.to_pincode, s.supplier_id, s.accounts_entity_id,
    s.cod_value, s.total_price,
    sa.contact AS consignee_phone_enc
FROM shipments s
LEFT JOIN shipment_addresses sa
       ON sa.shipment_no = s.shipment_no AND sa.type = 2
WHERE s.tracking_status IN (1900, 2030)
  AND s.shipment_date >= '2020-01-01'
  AND s.shipment_date <  '2022-01-01'
;

-- chunk 2: 2022-2023
SELECT
    s.shipment_no, s.shipment_date, s.tracking_status,
    s.from_pincode, s.to_pincode, s.supplier_id, s.accounts_entity_id,
    s.cod_value, s.total_price,
    sa.contact AS consignee_phone_enc
FROM shipments s
LEFT JOIN shipment_addresses sa
       ON sa.shipment_no = s.shipment_no AND sa.type = 2
WHERE s.tracking_status IN (1900, 2030)
  AND s.shipment_date >= '2022-01-01'
  AND s.shipment_date <  '2024-01-01'
;

-- chunk 3: 2024-now
SELECT
    s.shipment_no, s.shipment_date, s.tracking_status,
    s.from_pincode, s.to_pincode, s.supplier_id, s.accounts_entity_id,
    s.cod_value, s.total_price,
    sa.contact AS consignee_phone_enc
FROM shipments s
LEFT JOIN shipment_addresses sa
       ON sa.shipment_no = s.shipment_no AND sa.type = 2
WHERE s.tracking_status IN (1900, 2030)
  AND s.shipment_date >= '2024-01-01'
;
