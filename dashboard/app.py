"""Interactive dashboard over the cleaned healthcare provider fraud dataset.

Run with: streamlit run dashboard/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Provider Fraud Risk Dashboard", layout="wide", page_icon="🩺")

# ---------------------------------------------------------------------------
# Validated palette — light & dark variants (same design system used across
# all four portfolio dashboards, for visual consistency).
# ---------------------------------------------------------------------------
CATEGORICAL = {
    "light": ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"],
    "dark":  ["#3987e5", "#199e70", "#c98500", "#008300", "#9085e9", "#e66767", "#d55181", "#d95926"],
}
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
PAGE_PLANE = {"light": "#f9f9f7", "dark": "#0d0d0d"}
INK_PRIMARY = {"light": "#0b0b0b", "dark": "#ffffff"}
INK_SECONDARY = {"light": "#52514e", "dark": "#c3c2b7"}
GRIDLINE = {"light": "#e1e0d9", "dark": "#2c2c2a"}
BASELINE = {"light": "#c3c2b7", "dark": "#383835"}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def _mix(hex_color: str, toward_hex: str, t: float) -> str:
    """Blend hex_color toward toward_hex by fraction t (0 = hex_color, 1 = toward_hex)."""
    r1, g1, b1 = _hex_to_rgb(hex_color)
    r2, g2, b2 = _hex_to_rgb(toward_hex)
    r, g, b = (round(a + (b - a) * t) for a, b in ((r1, r2), (g1, g2), (b1, b2)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha})"


def sequential_scale(color: str, dark_mode: bool) -> list:
    """Two-stop light->color sequential colorscale for gradient bars/columns."""
    light_end = _mix(color, "#000000" if dark_mode else "#ffffff", 0.6)
    return [[0, light_end], [1, color]]


st.sidebar.toggle("\U0001f319 Dark mode", value=False, key="dark_mode")
theme = "dark" if st.session_state.dark_mode else "light"

CAT = CATEGORICAL[theme]
SURF = SURFACE[theme]
PAGE_BG = PAGE_PLANE[theme]
INK = INK_PRIMARY[theme]
INK2 = INK_SECONDARY[theme]
GRID = GRIDLINE[theme]
BASE = BASELINE[theme]

FRAUD_STATUS_COLORS = {"No": CAT[3], "Yes": CAT[5]}

PLOTLY_LAYOUT = dict(
    template="plotly_dark" if theme == "dark" else "plotly_white",
    paper_bgcolor=SURF,
    plot_bgcolor=SURF,
    font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=INK),
    title_font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color=INK, size=15),
    legend=dict(font=dict(color=INK)),
    margin=dict(l=10, r=10, t=40, b=10),
)

PAGE_BG_2 = _mix(PAGE_BG, CAT[0], 0.07)

st.markdown(
    f"""
    <style>
    html, body,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stHeader"],
    [data-testid="stBottomBlockContainer"] {{
        background: linear-gradient(180deg, {PAGE_BG} 0%, {PAGE_BG_2} 100%) !important;
    }}
    .stApp {{ background: linear-gradient(180deg, {PAGE_BG} 0%, {PAGE_BG_2} 100%) !important; }}
    section[data-testid="stSidebar"] {{ background-color: {SURF} !important; }}
    h1, h2, h3, p, span, label, div {{ color: {INK}; }}
    .stat-card {{
        background: linear-gradient(135deg, {SURF} 0%, var(--accent-tint) 100%);
        border-radius: 10px;
        padding: 14px 18px;
        border-left: 6px solid var(--accent);
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
        height: 100%;
    }}
    .stat-label {{ font-size: 0.8rem; color: {INK2}; margin-bottom: 6px; }}
    .stat-value {{ font-size: 1.6rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    providers = pd.read_parquet(processed_dir / "provider_features.parquet")
    claims = pd.read_parquet(
        processed_dir / "claims.parquet",
        columns=["Provider", "claim_type", "State", "InscClaimAmtReimbursed", "PotentialFraud"],
    )
    claims["claim_type"] = claims["claim_type"].astype("category")
    claims["State"] = claims["State"].astype("category")
    claims["PotentialFraud"] = claims["PotentialFraud"].astype("category")
    return providers, claims


def style_axes(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(showgrid=False, linecolor=BASE, tickfont=dict(color=INK2))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


def stat_card(label: str, value: str, accent: str, icon: str = "") -> None:
    accent_tint = _mix(SURF, accent, 0.16)
    st.markdown(
        f"""
        <div class="stat-card" style="--accent: {accent}; --accent-tint: {accent_tint}">
            <div class="stat-label">{icon}  {label}</div>
            <div class="stat-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


providers, claims = load_data()

st.title("🩺 Provider Fraud Risk Dashboard")
st.caption(
    "5,410 Medicare providers, 558K claims (CMS-derived, Kaggle). Data cleaned in "
    "`01_etl.ipynb`; analysis behind this dashboard in `02_eda.ipynb` / `03_deep_dive.ipynb`."
)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")

fraud_filter = st.sidebar.radio("Fraud status", ["All", "Fraud-flagged only", "Clean only"], index=0)

min_claims = st.sidebar.slider(
    "Minimum claims per provider", min_value=0, max_value=int(providers["n_claims"].quantile(0.95)), value=0
)

mask = providers["n_claims"] >= min_claims
if fraud_filter == "Fraud-flagged only":
    mask &= providers["PotentialFraud"] == "Yes"
elif fraud_filter == "Clean only":
    mask &= providers["PotentialFraud"] == "No"

filtered = providers[mask]

if filtered.empty:
    st.warning("No providers match the current filters.")
    st.stop()

filtered_claims = claims[claims["Provider"].isin(filtered["Provider"])]

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
total_providers = len(filtered)
fraud_rate = (filtered["PotentialFraud"] == "Yes").mean()
total_reimbursed = filtered["total_reimbursed"].sum()
avg_claims = filtered["n_claims"].mean()
avg_beneficiaries = filtered["n_beneficiaries"].mean()


def _rate_accent(rate: float, good: float, warn: float) -> str:
    if pd.isna(rate):
        return INK2
    if rate <= good:
        return STATUS["good"]
    if rate <= warn:
        return STATUS["warning"]
    return STATUS["critical"]


fraud_accent = _rate_accent(fraud_rate, 0.05, 0.15)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    stat_card("Providers", f"{total_providers:,}", CAT[0], "🩺")
with k2:
    stat_card("Fraud rate", f"{fraud_rate*100:.1f}%", fraud_accent, "\U0001f6a8")
with k3:
    stat_card("Total reimbursed", f"${total_reimbursed/1e6:.1f}M", CAT[4], "\U0001f4b0")
with k4:
    stat_card("Avg claims / provider", f"{avg_claims:.0f}", CAT[1], "\U0001f4cb")
with k5:
    stat_card("Avg beneficiaries / provider", f"{avg_beneficiaries:.0f}", CAT[2], "\U0001f465")

st.divider()

# ---------------------------------------------------------------------------
# Fraud outcome & claim volume distribution
# ---------------------------------------------------------------------------
st.subheader("Fraud outcome & claim volume")

c1, c2 = st.columns(2)
with c1:
    outcome_counts = filtered["PotentialFraud"].value_counts().reindex(["No", "Yes"]).reset_index()
    outcome_counts.columns = ["fraud_status", "providers"]
    fig = px.bar(
        outcome_counts, x="providers", y="fraud_status", orientation="h",
        color="fraud_status", color_discrete_map=FRAUD_STATUS_COLORS,
    )
    fig.update_traces(hovertemplate="%{y}: %{x:,} providers<extra></extra>")
    fig.update_layout(title="Providers by fraud status", xaxis_title="Providers", yaxis_title="", showlegend=False)
    st.plotly_chart(style_axes(fig), width="stretch")
with c2:
    fig = px.histogram(
        filtered.assign(n_claims_clipped=filtered["n_claims"].clip(upper=500)),
        x="n_claims_clipped", nbins=50, color_discrete_sequence=[CAT[0]],
    )
    fig.update_traces(hovertemplate="%{x} claims: %{y} providers<extra></extra>")
    fig.update_layout(
        title="Claims per provider (clipped at 500)", xaxis_title="Claims", yaxis_title="Providers",
    )
    st.plotly_chart(style_axes(fig), width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Scale: the dominant fraud signal
# ---------------------------------------------------------------------------
st.subheader("Scale — the dominant fraud signal")

c1, c2 = st.columns(2)
with c1:
    scale_stats = filtered.groupby("PotentialFraud", observed=True)[["n_claims", "total_reimbursed"]].mean().reset_index()
    fig = px.bar(
        scale_stats, x="PotentialFraud", y="n_claims", color="PotentialFraud",
        color_discrete_map=FRAUD_STATUS_COLORS,
    )
    fig.update_traces(hovertemplate="%{x}: %{y:.0f} claims<extra></extra>")
    fig.update_layout(title="Avg claims per provider by fraud status", xaxis_title="", yaxis_title="Avg claims", showlegend=False)
    st.plotly_chart(style_axes(fig), width="stretch")
with c2:
    filtered_q = filtered.copy()
    filtered_q["volume_quartile"] = pd.qcut(filtered_q["n_claims"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
    by_quartile = filtered_q.groupby("volume_quartile", observed=True)["PotentialFraud"].apply(lambda s: (s == "Yes").mean()).reset_index()
    by_quartile.columns = ["volume_quartile", "fraud_rate"]
    fig = px.bar(
        by_quartile, x="volume_quartile", y="fraud_rate",
        color="fraud_rate", color_continuous_scale=sequential_scale(CAT[5], theme == "dark"),
    )
    fig.update_traces(hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    fig.update_layout(
        title="Fraud rate by claim-volume quartile", xaxis_title="Claim volume quartile (Q4 = most)",
        yaxis_title="Fraud rate", coloraxis_showscale=False,
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(style_axes(fig), width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Claim type mix & state concentration
# ---------------------------------------------------------------------------
st.subheader("Claim type mix & geographic concentration")

c1, c2 = st.columns(2)
with c1:
    claim_type_counts = filtered_claims["claim_type"].value_counts().reset_index()
    claim_type_counts.columns = ["claim_type", "claims"]
    fig = px.bar(
        claim_type_counts, x="claims", y="claim_type", orientation="h",
        color="claim_type", color_discrete_sequence=[CAT[1], CAT[0]],
    )
    fig.update_traces(hovertemplate="%{y}: %{x:,} claims<extra></extra>")
    fig.update_layout(title="Claims by type", xaxis_title="Claims", yaxis_title="", showlegend=False)
    st.plotly_chart(style_axes(fig), width="stretch")
with c2:
    state_counts = filtered_claims["State"].value_counts()
    top_states = state_counts.head(10).reset_index()
    top_states.columns = ["state_code", "claims"]
    top_states["state_code"] = "State " + top_states["state_code"].astype(str)
    fig = px.bar(
        top_states.sort_values("claims"), x="claims", y="state_code",
        color="claims", color_continuous_scale=sequential_scale(CAT[4], theme == "dark"),
    )
    fig.update_traces(hovertemplate="%{y}: %{x:,} claims<extra></extra>")
    fig.update_layout(
        title="Top 10 state codes by claim volume", xaxis_title="Claims", yaxis_title="",
        coloraxis_showscale=False,
    )
    st.plotly_chart(style_axes(fig), width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Physician & beneficiary reach
# ---------------------------------------------------------------------------
st.subheader("Physician & beneficiary reach")

c1, c2 = st.columns(2)
with c1:
    reach_stats = filtered.groupby("PotentialFraud", observed=True)["n_distinct_physicians"].mean().reset_index()
    fig = px.bar(
        reach_stats, x="PotentialFraud", y="n_distinct_physicians", color="PotentialFraud",
        color_discrete_map=FRAUD_STATUS_COLORS,
    )
    fig.update_traces(hovertemplate="%{x}: %{y:.1f} physicians<extra></extra>")
    fig.update_layout(title="Avg distinct physicians by fraud status", xaxis_title="", yaxis_title="Avg physicians", showlegend=False)
    st.plotly_chart(style_axes(fig), width="stretch")
with c2:
    reach_stats2 = filtered.groupby("PotentialFraud", observed=True)["n_states"].mean().reset_index()
    fig = px.bar(
        reach_stats2, x="PotentialFraud", y="n_states", color="PotentialFraud",
        color_discrete_map=FRAUD_STATUS_COLORS,
    )
    fig.update_traces(hovertemplate="%{x}: %{y:.1f} states<extra></extra>")
    fig.update_layout(title="Avg distinct state codes by fraud status", xaxis_title="", yaxis_title="Avg states", showlegend=False)
    st.plotly_chart(style_axes(fig), width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Underlying data
# ---------------------------------------------------------------------------
with st.expander("View filtered provider data (first 1,000 rows)"):
    preview_cols = [
        "Provider", "PotentialFraud", "n_claims", "total_reimbursed", "avg_reimbursed",
        "n_beneficiaries", "n_distinct_physicians", "n_states", "pct_inpatient",
    ]
    st.dataframe(
        filtered[preview_cols].sort_values("total_reimbursed", ascending=False).head(1000),
        width="stretch",
        height=300,
    )
    st.caption(f"{len(filtered):,} providers match the current filters (showing top 1,000 by reimbursement).")
