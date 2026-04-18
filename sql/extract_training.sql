  SELECT
      s.id                              AS shipment_id,
      s.shipment_no,
      s.tracking_status,
      s.shipment_date,
      s.from_pincode,
      s.to_pincode,
      s.cod_value,
      s.total_price,
      s.product_value,
      s.invoice_weight,
      s.supplier_id,
      s.accounts_entity_id,
      s.channel_id,
      si.service_type,
      si.mode_transport,
      sa.contact                                                   AS consignee_phone_enc,
      CONCAT_WS(' ',
          sa.address_line_1, sa.address_line_2, sa.address_line_3) AS consignee_address,
      sa.city                                                      AS consignee_city,
      sa.state                                                     AS consignee_state,
      smd.pickup_date,
      smd.delivered_date,
      smd.rto_delivered_date,
      smd.rto_initiated_date,
      (SELECT COUNT(*) FROM ndr n
          WHERE n.shipment_no = s.shipment_no
            AND n.created_at < COALESCE(smd.delivered_date, smd.rto_delivered_date)
      )                                                            AS ndr_attempts,
      (SELECT n.partner_comment FROM ndr n
          WHERE n.shipment_no = s.shipment_no
          ORDER BY n.created_at ASC LIMIT 1
      )                                                            AS first_ndr_partner_comment,
      (SELECT n.customer_response FROM ndr n
          WHERE n.shipment_no = s.shipment_no
          ORDER BY n.created_at ASC LIMIT 1
      )                                                            AS first_ndr_customer_response,
      li.item_count,
      li.total_qty,
      li.primary_product_name
  FROM shipments s
  LEFT JOIN shipment_addresses sa
         ON sa.shipment_no = s.shipment_no
        AND sa.type = 2
  LEFT JOIN shipment_inputs si
         ON si.shipment_no = s.shipment_no
  LEFT JOIN shipment_milestone_dates smd
         ON smd.shipment_no = s.shipment_no
  LEFT JOIN (
      SELECT
          sli.shipment_no,
          COUNT(*)          AS item_count,
          SUM(sli.quantity) AS total_qty,
          SUBSTRING_INDEX(
              GROUP_CONCAT(sli.product_name ORDER BY sli.product_value DESC SEPARATOR '||'),
              '||', 1
          )                 AS primary_product_name
      FROM shipment_line_items sli
      WHERE sli.deleted_at IS NULL
      GROUP BY sli.shipment_no
  ) li ON li.shipment_no = s.shipment_no
  WHERE s.tracking_status IN (1900, 2030)
    AND s.shipment_date >= DATE_SUB(CURRENT_DATE, INTERVAL 12 MONTH)
  ;

