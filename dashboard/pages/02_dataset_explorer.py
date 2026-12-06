"""Page 2 — Dataset Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from dashboard.components.charts import (
    plot_dataset_timeline_with_gaps,
    plot_hourly_and_weekday_profiles,
    plot_missing_hours_by_year,
    plot_volume_distribution_and_heatmap,
)
from dashboard.components.data_tables import render_formatted_table
from dashboard.components.metric_cards import (
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.components.status_panels import check_required_artifacts, render_presentation_banner
from dashboard.services.dataset_service import (
    build_gap_preserving_series,
    compute_temporal_gap_table,
    get_window_sample_bundle,
    load_cleaned_hourly_series,
    load_dataset_metadata,
    load_prepared_partition_dataset,
)


def render() -> None:
    """Render Page 2 — Dataset Explorer."""
    render_page_header(
        title="Dataset Explorer — Metro Interstate Traffic Volume",
        subtitle="Genuine hourly I-94 single-station historical records, natural gap audit, and leakage-safe preprocessing",
        badge_text="UCI ID 492 • CC BY 4.0 • Zero Synthetic Observations",
    )
    render_presentation_banner()

    ok, _ = check_required_artifacts(
        [
            "D2 Data Audit Report",
            "Interim Cleaned CSV",
            "D3 Preprocessing Manifest",
            "D3 Split Manifest",
        ]
    )
    if not ok:
        return

    meta = load_dataset_metadata()
    audit = meta["data_audit"]
    prep_sum = meta["preprocessing_summary"]
    split_man = meta["split_manifest"]
    raw_man = meta["raw_manifest"]
    df = load_cleaned_hourly_series()
    gap_table = compute_temporal_gap_table()

    render_kpi_row(
        [
            {
                "label": "Raw CSV Rows",
                "value": f"{audit['dimensions']['raw_row_count']:,}",
                "delta": "2012-10-02 to 2018-09-30",
            },
            {
                "label": "Unique Hourly Timestamps",
                "value": f"{prep_sum['cleaning_summary']['final_unique_timestamps']:,}",
                "delta": f"{audit['duplicates_and_conflicts']['exact_duplicate_excess_rows']} exact duplicates removed",
            },
            {
                "label": "Absent Nominal Hours",
                "value": f"{audit['temporal_continuity']['all_valid_unique_timestamps']['absent_hourly_timestamps']:,}",
                "delta": f"{audit['temporal_continuity']['all_valid_unique_timestamps']['missing_hour_pct']:.2f}% naturally absent",
            },
            {
                "label": "Continuous Segments",
                "value": f"{prep_sum['cleaning_summary']['continuous_segments']:,}",
                "delta": f"{len(gap_table):,} inter-segment gaps (>1h)",
            },
        ]
    )

    with st.expander("Dataset Attribution, Station Scope & Caveats (D2 Audit)", expanded=False):
        st.markdown(
            f"""
            - **Citation:** {raw_man["citation"]}
            - **Monitoring Scope:** Single westbound I-94 traffic station between Minneapolis and St. Paul (MN DoT ATR 301).
            - **Repeated Timestamp Audit:** `{audit["duplicates_and_conflicts"]["repeated_timestamp_groups"]:,}` repeated timestamp groups (`{audit["duplicates_and_conflicts"]["repeated_timestamp_rows"]:,}` rows) had `{audit["duplicates_and_conflicts"]["conflicting_traffic_groups"]}` traffic-volume conflicts (variations occurred in weather descriptions only).
            - **Natural Gaps Caveat:** Absent timestamps (`11,976` nominal hours across `2,588` gaps) reflect unrecorded intervals in the source dataset—not confirmed hardware outages. Missing hours are preserved as genuine discontinuities (`connectgaps=False`) and never interpolated.
            - **Timezone & DST Note:** Local US Central Time (`America/Chicago`); daylight-saving fallback repeats one autumn hour and skips one spring hour.
            - **Holiday Marker Semantics:** Holidays appear exclusively at midnight (`00:00`, `53` consolidated observations); remaining hours of holiday dates carry `"None"`.
            """
        )

    render_section_header("Interactive Historical Filter")
    min_d = df["date_time"].min().date()
    max_d = df["date_time"].max().date()
    f1, f2, f3, f4 = st.columns([1.1, 1.5, 1.2, 1.0])
    with f1:
        part_filter = st.selectbox("Partition", ["All", "train", "validation", "test"], index=0)
    with f2:
        date_range = st.date_input(
            "Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d
        )
    with f3:
        hour_range = st.slider("Hour of Day", min_value=0, max_value=23, value=(0, 23))
    with f4:
        day_type = st.selectbox("Day Type", ["All Days", "Weekdays Only", "Weekends Only"])

    filt = df.copy()
    if part_filter != "All":
        filt = filt[filt["partition"] == part_filter]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start = pd.Timestamp(date_range[0])
        d_end = pd.Timestamp(date_range[1]) + pd.Timedelta(hours=23)
        filt = filt[(filt["date_time"] >= d_start) & (filt["date_time"] <= d_end)]
    filt = filt[(filt["hour"] >= hour_range[0]) & (filt["hour"] <= hour_range[1])]
    if day_type == "Weekdays Only":
        filt = filt[~filt["is_weekend"]]
    elif day_type == "Weekends Only":
        filt = filt[filt["is_weekend"]]

    st.caption(f"Filtered records: **{len(filt):,}** hourly observations.")

    if not filt.empty:
        # Show timeline with explicit NaN discontinuities preserved.
        # When viewing full span, slice cleanly to last 6,000 points or selected range with note if huge.
        timeline_src = filt
        if len(timeline_src) > 12000:
            st.caption(
                "Showing chronological preview of filtered span (select a narrower date range or single partition to zoom in cleanly without skipping intervals)."
            )
            timeline_src = filt.iloc[-12000:]
        gap_series = build_gap_preserving_series(timeline_src)
        st.plotly_chart(plot_dataset_timeline_with_gaps(gap_series), use_container_width=True)

        c_a, c_b = st.columns(2)
        fig_hr, fig_wk = plot_hourly_and_weekday_profiles(filt)
        fig_hist, fig_hm = plot_volume_distribution_and_heatmap(filt)
        with c_a:
            st.plotly_chart(fig_hr, use_container_width=True)
            st.plotly_chart(fig_hist, use_container_width=True)
        with c_b:
            st.plotly_chart(fig_wk, use_container_width=True)
            st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.warning("No observations match the selected filter criteria.")

    render_section_header("Chronological Splits, Temporal Gaps & Window Inspection")
    split_rows = [
        {
            "Partition": p_name.title(),
            "Observations": p_data["observation_count"],
            "Ratio": p_data["actual_ratio"],
            "Start Timestamp": p_data["start_timestamp"],
            "End Timestamp": p_data["end_timestamp"],
            "Forecasting Windows (24h→1h)": p_data["window_count"],
        }
        for p_name, p_data in split_man["partitions"].items()
    ]
    render_formatted_table(pd.DataFrame(split_rows), precision=2)

    g1, g2 = st.columns([1.15, 1.0])
    with g1:
        st.plotly_chart(
            plot_missing_hours_by_year(
                audit["temporal_continuity"]["all_valid_unique_timestamps"]["missing_hours_by_year"]
            ),
            use_container_width=True,
        )
    with g2:
        st.markdown("**Largest Inter-Segment Temporal Gaps (> 1h)**")
        top_gaps = gap_table.sort_values("missing_hourly_slots", ascending=False).head(12)
        render_formatted_table(top_gaps, precision=1, height=300)

    with st.expander("Inspect Historical Records & Single Sliding Window", expanded=False):
        t_left, t_right = st.columns([1.2, 1.0])
        with t_left:
            st.markdown("**Filtered Hourly Observations (First 200 Rows)**")
            render_formatted_table(
                filt[
                    [
                        "date_time",
                        "traffic_volume",
                        "holiday",
                        "is_holiday",
                        "partition",
                        "segment_id",
                    ]
                ].head(200),
                precision=1,
                height=300,
            )
        with t_right:
            win_part = st.selectbox(
                "Inspect Window Partition", ["test", "validation", "train"], key="ds_win_p"
            )
            ds = load_prepared_partition_dataset(win_part)
            w_idx = int(
                st.number_input(
                    "Window Index",
                    min_value=0,
                    max_value=len(ds) - 1,
                    value=0,
                    step=1,
                    key="ds_w_i",
                )
            )
            wb = get_window_sample_bundle(win_part, w_idx)
            w_df = pd.DataFrame(
                {
                    "timestamp": wb["historical_timestamps"].strftime("%Y-%m-%d %H:%M"),
                    "traffic_raw_vph": wb["clean_traffic_raw"],
                    "traffic_norm": wb["clean_model_input_v1"][:, 0],
                }
            )
            st.caption(
                f"Target `{wb['target_timestamp']}`: **{wb['target_raw']:.0f} vehicles/hour**"
            )
            render_formatted_table(w_df, precision=3, height=260)

    render_section_header("Preprocessing & Feature Engineering Summary")
    st.markdown(
        f"""
        - **Consolidation:** Exact duplicate rows (`17`) removed; conflicting/identical groups verified (`0` conflicts); `2,589` strictly contiguous 1-hour segments isolated so sliding windows never cross missing-hour gaps.
        - **Standard Features (`7`):** `traffic_volume` (Z-score standardized strictly on training observations: `mean = {prep_sum["scaler_summary"]["training_mean"]:.2f}`, `std = {prep_sum["scaler_summary"]["training_std"]:.2f}`, `ddof=0`), `hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`, `is_weekend`, and `is_holiday`.
        - **Conservative Splitting:** Chronological `60% / 20% / 20%` (`13,620` train / `7,541` val / `7,662` test windows) with zero cross-partition window boundary leakage.
        """
    )
