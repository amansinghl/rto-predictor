# rto-predictor

in-house rto scoring. replaces external `getos1.com` api.

lightgbm + isotonic calibrator, streamlit UI for single shipment + bulk csv upload.

## layout

```
sql/extract_training.sql   replica extract, run manually
src/config.py              paths, constants, feature list
src/phone.py               AES-128-ECB normalize + hash (matches ContactEncryption.php)
src/data.py                load parquet, derive label
src/features.py            rolling LOO rates (train) + point lookups (serve) + address/product
src/train.py               features → lgbm + isotonic + lookups → models/bundle.joblib
src/predict.py             load bundle, score df or single row
app.py                     streamlit: single form + bulk upload tab
sample.csv                 header template for bulk upload
Dockerfile                 non-root, healthcheck, streamlit on :8501
deploy/                    systemd + nginx + basic auth on vps
```

## setup

```bash
uv sync
cp .env.example .env   # paste CONTACT_ENCRYPTION_KEY from ecom3-api
```

## pipeline

### 1. extract (manual, one-time / monthly refresh)

run `sql/extract_training.sql` on read replica. drop csv at `data/raw/shipments_12mo.csv`, then:

```bash
uv run python -c "import pandas as pd; pd.read_csv('data/raw/shipments_12mo.csv', low_memory=False).to_parquet('data/raw/shipments.parquet', index=False)"
```

### 2. train

```bash
uv run python -m src.train
# or custom input:
uv run python -m src.train path/to/shipments.parquet
```

produces `models/bundle.joblib` containing model, calibrator, lookups, feature schema, metrics.

prints test metrics + threshold table. retrain overwrites the bundle.

### 3. run app

```bash
uv run streamlit run app.py
# open http://localhost:8501
```

two tabs:
- **single shipment**: fill form, see probability + low/medium/high band
- **bulk upload**: download `sample.csv`, fill, upload, get scored csv

## current metrics (12mo, 826k rows, 8.5% rto)

- roc-auc **0.945**, pr-auc **0.63**, brier-cal **0.060**
- best f1 **0.56** @ threshold 0.75 (precision 58%, recall 54%)
- at threshold 0.7: precision 55%, recall 57%
- at threshold 0.5: precision 37%, recall 80%

## deploy

see `deploy/README.md`. docker + systemd + nginx basic auth on a vps.

## phone cli

```bash
uv run python -m src.phone 9000000000          # normalize + hash
uv run python -m src.phone 'ENC:5XLf...=='     # strip prefix
uv run python -m src.phone -d 'ENC:5XLf...=='  # decrypt back
cat phones.txt | uv run python -m src.phone -  # batch
```

## schema notes

- tracking codes: `1900=shipment_delivered`, `2030=rto_delivered` (only these used for training)
- phone encryption: `vamaship/Utils/ContactEncryption.php` — aes-128-ecb + `ENC:` prefix, rolled out feb-22-2026
- ndr features excluded — they leak post-booking info

## retrain cadence

bundle has `trained_at` + schema_version baked in. shown in app header. retrain monthly with fresh extract — lookups drift otherwise.
