# deploy

streamlit app on a vps, exposed at `http://<vps-ip>:8501`. no nginx, no TLS.
tested on ubuntu 24.04. any 2vcpu / 4gb vps works.

> **security note**: port 8501 is open — anyone who knows the IP can use the app. lock it to known IPs with ufw (step 5) or put nginx + basic auth in front later.

## 0. prereqs on vps

```bash
sudo apt update && sudo apt install -y docker.io
sudo systemctl enable --now docker
```

## 1. push code + bundle from laptop

```bash
rsync -avz \
  --exclude='.venv' --exclude='__pycache__' --exclude='.git' \
  --exclude='data/raw' --exclude='data/processed' \
  /home/dmann/realm/ship/rto-predictor/ root@<vps-ip>:/opt/rto-predictor/
```

`models/bundle.joblib` ships along since `models/` is not excluded. bundle is the only model artifact.

## 2. .env on vps

```bash
ssh root@<vps-ip>
cd /opt/rto-predictor
cp .env.example .env
nano .env   # paste CONTACT_ENCRYPTION_KEY
chmod 600 .env
```

## 3. build image + start

```bash
cd /opt/rto-predictor
docker build -t rto-predictor:latest .

cp deploy/rto-predictor.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now rto-predictor
systemctl status rto-predictor

curl -fsS http://127.0.0.1:8501/_stcore/health   # → ok
```

open `http://<vps-ip>:8501` in a browser.

## 4. firewall (open port)

```bash
ufw allow 22/tcp
ufw allow 8501/tcp
ufw enable
```

## 5. lock down to known IPs (recommended)

```bash
ufw delete allow 8501/tcp
ufw allow from <your-ip>     to any port 8501 proto tcp
ufw allow from <teammate-ip> to any port 8501 proto tcp
ufw reload && ufw status
```

## retrain workflow

bundle mounts into the container at runtime (read-only) — no image rebuild for model refresh.

```bash
# on laptop
# 1. export fresh data via sql/extract_training.sql → data/raw/shipments_12mo.csv
uv run python -c "import pandas as pd; pd.read_csv('data/raw/shipments_12mo.csv', low_memory=False).to_parquet('data/raw/shipments.parquet', index=False)"

# 2. train (overwrites models/bundle.joblib, prints metrics)
uv run python -m src.train

# 3. ship bundle + restart
rsync -avz models/bundle.joblib root@<vps-ip>:/opt/rto-predictor/models/
ssh root@<vps-ip> 'systemctl restart rto-predictor'
```

## code changes (not model)

when app.py / src/ changes, rebuild image on vps:

```bash
rsync -avz --exclude='.venv' --exclude='__pycache__' --exclude='.git' \
  /home/dmann/realm/ship/rto-predictor/ root@<vps-ip>:/opt/rto-predictor/
ssh root@<vps-ip> 'cd /opt/rto-predictor && docker build -t rto-predictor:latest . && systemctl restart rto-predictor'
```

## logs

```bash
journalctl -u rto-predictor -f
docker logs -f rto-predictor
```
