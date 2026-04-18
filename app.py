"""streamlit UI: single shipment + bulk upload scoring."""
import io
import pandas as pd
import streamlit as st
from src.predict import get_predictor, band
from src.config import INPUT_COLUMNS, FIELD_DESCRIPTIONS, SAMPLE_CSV, BAND_LOW, BAND_HIGH

st.set_page_config(page_title="rto predictor", page_icon="📦", layout="wide")
st.title("rto predictor")

try:
    predictor = get_predictor()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()

st.caption(
    f"model trained {predictor.trained_at[:19]}  ·  "
    f"test roc-auc {predictor.metrics['roc_auc']:.3f}  ·  "
    f"best-f1 {predictor.metrics['best_f1']['f1']:.3f} "
    f"(prec {predictor.metrics['best_f1']['precision']:.2f}, "
    f"recall {predictor.metrics['best_f1']['recall']:.2f})"
)

tab_single, tab_bulk, tab_info = st.tabs(["single shipment", "bulk upload", "model info"])


BAND_BADGE = {"low": "🟢 LOW", "medium": "🟡 MEDIUM", "high": "🔴 HIGH"}


with tab_single:
    c1, c2 = st.columns(2)
    with c1:
        phone = st.text_input("customer phone", value="9000000000")
        from_pincode = st.number_input("from pincode", value=221302, step=1)
        to_pincode = st.number_input("to pincode", value=452010, step=1)
        city = st.text_input("city", value="Indore")
        state = st.text_input("state", value="Madhya Pradesh")
        address = st.text_area("address", value="FLAT 402 SHYAM NAGAR BHANGARH ROAD INDORE")
        product = st.text_input("product name", value="cotton kurta XL")
    with c2:
        is_cod = st.checkbox("cod", value=True)
        cod_value = st.number_input("cod value", value=499.0, step=100.0, min_value=0.0)
        total_price = st.number_input("total price", value=499.0, step=100.0, min_value=0.0)
        product_value = st.number_input("product value", value=499.0, step=100.0, min_value=0.0)
        weight = st.number_input("invoice weight (kg)", value=0.5, step=0.1, min_value=0.0)
        supplier_id = st.number_input("supplier id (courier)", value=191, step=1, min_value=0)
        entity_id = st.number_input("accounts entity id", value=20247, step=1, min_value=0)
        item_count = st.number_input("item count", value=1, step=1, min_value=0)
        total_qty = st.number_input("total qty", value=1, step=1, min_value=0)

    if st.button("score", type="primary"):
        row = {
            "consignee_phone": phone,
            "from_pincode": int(from_pincode), "to_pincode": int(to_pincode),
            "consignee_city": city, "consignee_state": state,
            "consignee_address": address, "primary_product_name": product,
            "is_cod": int(is_cod),
            "cod_value": cod_value if is_cod else 0.0,
            "total_price": total_price, "product_value": product_value,
            "invoice_weight": weight,
            "supplier_id": int(supplier_id),
            "accounts_entity_id": int(entity_id),
            "item_count": int(item_count), "total_qty": int(total_qty),
        }
        result = predictor.score_one(row)
        st.metric("rto probability", f"{result['rto_prob']:.2f}")
        st.markdown(f"### {BAND_BADGE[result['risk_band']]} risk")


with tab_bulk:
    st.caption("upload a CSV of shipments. missing columns get defaults. unseen keys get the global rate.")
    if SAMPLE_CSV.exists():
        st.download_button(
            "download sample template",
            SAMPLE_CSV.read_bytes(),
            file_name="sample.csv",
            mime="text/csv",
        )

    up = st.file_uploader("shipments csv", type=["csv"])
    if up is not None:
        df = pd.read_csv(io.BytesIO(up.getvalue()))
        df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
        missing_required = [c for c in ["consignee_phone", "to_pincode"] if c not in df.columns]
        if missing_required:
            st.error(f"missing required columns: {missing_required}")
            st.stop()
        for c in INPUT_COLUMNS:
            if c not in df.columns:
                df[c] = None
        st.write(f"loaded **{len(df):,}** rows")

        if st.button("score all", type="primary"):
            with st.spinner("scoring..."):
                scored = predictor.score_df(df)
            st.success("done")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("rows", f"{len(scored):,}")
            col2.metric("mean prob", f"{scored['rto_prob'].mean():.2f}")
            col3.metric("high risk", f"{(scored['risk_band']=='high').sum():,}")
            col4.metric("low risk", f"{(scored['risk_band']=='low').sum():,}")

            st.dataframe(
                scored[["consignee_phone", "to_pincode", "supplier_id",
                        "cod_value", "rto_prob", "risk_band"]].head(200),
                use_container_width=True,
            )
            buf = io.BytesIO()
            scored.to_csv(buf, index=False)
            st.download_button(
                "download scored csv",
                buf.getvalue(),
                file_name="scored.csv",
                mime="text/csv",
            )


with tab_info:
    st.subheader("risk bands")
    st.markdown(
        f"- 🟢 **low**: prob < {BAND_LOW}\n"
        f"- 🟡 **medium**: {BAND_LOW} ≤ prob < {BAND_HIGH}\n"
        f"- 🔴 **high**: prob ≥ {BAND_HIGH}"
    )

    st.subheader("input fields")
    st.caption("what the form / bulk csv expects and how each field is used.")
    field_rows = [{"field": k, "description": v} for k, v in FIELD_DESCRIPTIONS.items()]
    st.dataframe(pd.DataFrame(field_rows), use_container_width=True, hide_index=True)

    st.subheader("feature importance")
    st.caption("lightgbm gain per feature. higher gain = model leans on it more.")
    b = predictor.booster
    imp = pd.DataFrame({
        "feature": b.feature_name(),
        "gain": b.feature_importance("gain"),
        "splits": b.feature_importance("split"),
    })
    imp["gain_pct"] = (imp["gain"] / imp["gain"].sum() * 100).round(2)
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    st.dataframe(
        imp[["feature", "gain_pct", "splits"]],
        use_container_width=True, hide_index=True,
    )
    st.bar_chart(imp.set_index("feature")["gain_pct"].head(15))

    st.subheader("test-set metrics")
    m = predictor.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("roc-auc", f"{m['roc_auc']:.3f}")
    c2.metric("pr-auc", f"{m['pr_auc']:.3f}")
    c3.metric("brier (cal)", f"{m['brier_cal']:.3f}")
    c4.metric("n test rows", f"{m['n_test']:,}")
    st.caption(
        f"best F1 {m['best_f1']['f1']:.3f} @ threshold {m['best_f1']['threshold']:.2f}  "
        f"(precision {m['best_f1']['precision']:.2%}, recall {m['best_f1']['recall']:.2%})"
    )

    st.subheader("threshold table")
    st.caption("precision/recall at different score cutoffs. pick the threshold that matches your risk appetite.")
    st.dataframe(pd.DataFrame(m["threshold_table"]), use_container_width=True, hide_index=True)
