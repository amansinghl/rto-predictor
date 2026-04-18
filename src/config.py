"""paths, constants, feature lists."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
BUNDLE = MODELS / "bundle.joblib"
SAMPLE_CSV = ROOT / "sample.csv"

for p in (DATA_RAW, DATA_PROC, MODELS):
    p.mkdir(parents=True, exist_ok=True)

if not os.environ.get("CONTACT_ENCRYPTION_KEY"):
    raise RuntimeError("CONTACT_ENCRYPTION_KEY missing. copy .env.example to .env.")

STATUS_DELIVERED = 1900
STATUS_RTO_DELIVERED = 2030

WINDOW_DAYS = 90
SCHEMA_VERSION = 1

BAND_LOW = 0.30
BAND_HIGH = 0.60

INPUT_COLUMNS = [
    "shipment_date", "from_pincode", "to_pincode",
    "is_cod", "cod_value", "total_price", "product_value", "invoice_weight",
    "supplier_id", "accounts_entity_id",
    "consignee_phone", "consignee_city", "consignee_state", "consignee_address",
    "primary_product_name", "item_count", "total_qty",
]

FIELD_DESCRIPTIONS = {
    "shipment_date": "booking date, informational only (not a feature).",
    "from_pincode": "warehouse pickup pincode. direct feature — pickup region affects RTO via distance + courier reach.",
    "to_pincode": "delivery pincode. direct feature + used for 90d rolling RTO rate by area.",
    "is_cod": "1 if COD, 0 if prepaid. **biggest single signal** — COD shipments RTO much more than prepaid.",
    "cod_value": "amount to collect on delivery. 0 for prepaid.",
    "total_price": "invoice amount. strong signal — order size correlates with RTO.",
    "product_value": "declared value of goods.",
    "invoice_weight": "package weight in kg. proxies category/fragility.",
    "supplier_id": "courier / logistics partner id. direct feature + 90d courier RTO rate lookup.",
    "accounts_entity_id": "merchant account id. not a direct feature — drives `rate_entity_90d` (merchant's historical RTO rate).",
    "consignee_phone": "customer phone. plaintext or ENC:... ciphertext. normalized internally. drives `rate_phone_90d` for repeat customers.",
    "consignee_city": "delivery city. direct feature.",
    "consignee_state": "delivery state. direct feature.",
    "consignee_address": "full delivery address. used for derived signals: length, word/digit/comma counts, resident/bad-address keywords.",
    "primary_product_name": "name of highest-value line item. used for derived signals: length, word count, digit presence, category flags (electronics, fashion, jewelry, etc).",
    "item_count": "number of distinct SKUs in order.",
    "total_qty": "sum of quantities across line items.",
}

FEATURES = [
    "from_pincode", "to_pincode",
    "consignee_city", "consignee_state",
    "is_cod", "cod_value", "total_price", "product_value", "invoice_weight",
    "supplier_id",
    "rate_to_pincode_90d", "rate_supplier_90d",
    "rate_entity_90d", "rate_phone_90d",
    "addr_length", "addr_word_count", "addr_digit_count",
    "addr_digit_ratio", "addr_comma_count",
    "addr_has_resident_kw", "addr_has_bad_kw",
    "prod_name_length", "prod_word_count", "prod_has_digit",
    "item_count", "total_qty",
    "cat_electronics", "cat_fashion", "cat_jewelry", "cat_health",
    "cat_beauty", "cat_home", "cat_food", "cat_books", "cat_toys",
]

CATEGORICAL = [
    "from_pincode", "to_pincode", "supplier_id",
    "consignee_city", "consignee_state",
]
