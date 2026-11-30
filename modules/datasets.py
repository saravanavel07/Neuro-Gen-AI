"""Dataset Management page for CSV upload, validation, preprocessing, and train/test splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from config.settings import get_settings, safe_resolve_in_dir
from config.theme import render_metric_card, render_page_header
from database.db import get_db


def render_datasets_page() -> None:
    render_page_header(
        "DATA INGESTION & HYGIENE",
        "Dataset Management",
        "Upload CSV datasets, inspect schema quality, detect missing/duplicate values, preprocess records, and export train/test splits.",
    )

    settings = get_settings()
    db = get_db()

    uploaded = st.file_uploader("Upload CSV Dataset", type=["csv"], key="ds_mgr_upload")
    if uploaded is not None:
        safe_path = safe_resolve_in_dir(settings.datasets_dir, uploaded.name)
        safe_path.write_bytes(uploaded.getvalue())
        df_new = pd.read_csv(safe_path)
        db.register_dataset(
            name=safe_path.name,
            file_path=str(safe_path),
            row_count=len(df_new),
            column_count=len(df_new.columns),
            columns=list(df_new.columns),
            missing_values_count=int(df_new.isna().sum().sum()),
            duplicate_rows_count=int(df_new.duplicated().sum()),
            description="Uploaded via Dataset Management.",
        )
        st.success(f"Registered '{safe_path.name}' ({len(df_new)} rows, {len(df_new.columns)} columns).")

    datasets = db.list_datasets()
    if not datasets:
        st.info("No datasets registered yet.")
        return

    selected_name = st.selectbox("Select Dataset to Inspect", options=[d["name"] for d in datasets])
    ds_rec = db.get_dataset(selected_name)
    file_path = Path(ds_rec["file_path"])
    if not file_path.exists():
        st.error(f"Dataset file missing on disk: {file_path.name}")
        return

    df = pd.read_csv(file_path)
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Rows", len(df))
    with k2:
        render_metric_card("Columns", len(df.columns))
    with k3:
        render_metric_card("Missing Cells", missing_total)
    with k4:
        render_metric_card("Duplicate Rows", dup_total)

    t_prev, t_prep, t_split = st.tabs(["Preview & Column Inspection", "Preprocessing & Validation", "Train / Test Split"])

    with t_prev:
        st.dataframe(df.head(25), use_container_width=True, hide_index=True)
        col_profile = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": [str(df[c].dtype) for c in df.columns],
                "non_null": [int(df[c].notna().sum()) for c in df.columns],
                "missing": [int(df[c].isna().sum()) for c in df.columns],
                "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.markdown("#### Column Schema & Missing-Value Audit")
        st.dataframe(col_profile, use_container_width=True, hide_index=True)

    with t_prep:
        st.markdown("#### Clean & Persist Preprocessed Copy")
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            drop_dups = st.checkbox("Remove duplicate rows", value=True)
            impute_num = st.selectbox("Numeric Missing Imputation", options=["median", "mean", "zero"])
        with c_p2:
            impute_cat = st.selectbox("Categorical Missing Imputation", options=["most_frequent", "constant_unknown"])
            out_name = st.text_input("Output Dataset Filename", value=f"clean_{file_path.name}")

        if st.button("Apply Preprocessing & Save Dataset", type="primary"):
            proc = df.copy()
            if drop_dups:
                proc = proc.drop_duplicates()
            for col in proc.columns:
                if pd.api.types.is_numeric_dtype(proc[col]):
                    if proc[col].isna().any():
                        fill_val = 0.0 if impute_num == "zero" else (proc[col].mean() if impute_num == "mean" else proc[col].median())
                        proc[col] = proc[col].fillna(fill_val)
                else:
                    if proc[col].isna().any():
                        fill_val = "unknown" if impute_cat == "constant_unknown" else (proc[col].mode().iloc[0] if not proc[col].mode().empty else "unknown")
                        proc[col] = proc[col].fillna(fill_val)

            target_file = safe_resolve_in_dir(settings.datasets_dir, out_name if out_name.endswith(".csv") else f"{out_name}.csv")
            proc.to_csv(target_file, index=False)
            db.register_dataset(
                name=target_file.name,
                file_path=str(target_file),
                row_count=len(proc),
                column_count=len(proc.columns),
                columns=list(proc.columns),
                missing_values_count=int(proc.isna().sum().sum()),
                duplicate_rows_count=int(proc.duplicated().sum()),
                target_column=ds_rec.get("target_column", ""),
                description=f"Preprocessed from {file_path.name}.",
            )
            st.success(f"Saved cleaned dataset '{target_file.name}' ({len(proc)} rows, 0 missing).")
            st.rerun()

    with t_split:
        split_target = st.selectbox("Stratify Target Column", options=list(df.columns), index=len(df.columns) - 1)
        split_ratio = st.slider("Test Split Ratio", 0.1, 0.4, 0.2, 0.05)
        if st.button("Generate Train/Test Split Preview"):
            clean_s = df.dropna(subset=[split_target])
            strat = clean_s[split_target] if clean_s[split_target].value_counts().min() >= 2 else None
            tr_df, te_df = train_test_split(clean_s, test_size=split_ratio, random_state=42, stratify=strat)
            s1, s2 = st.columns(2)
            with s1:
                st.write(f"**Train Split:** {len(tr_df)} rows")
                st.download_button("Download Train CSV", data=tr_df.to_csv(index=False), file_name=f"train_{file_path.name}", mime="text/csv")
            with s2:
                st.write(f"**Test Split:** {len(te_df)} rows")
                st.download_button("Download Test CSV", data=te_df.to_csv(index=False), file_name=f"test_{file_path.name}", mime="text/csv")
