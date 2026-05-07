# ═══════════════════════════════════════════════════════════════
#  NUTRITION ANALYTICS  |  Prob & Stats Project · Spring 2026
#  pip install streamlit pandas numpy plotly scipy scikit-learn openpyxl
#  streamlit run app.py
#  Keep JME_Country_Estimates_March_2026.xlsx in the same folder
# ═══════════════════════════════════════════════════════════════

import warnings; warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# ── Page config ────────────────────────────────────────────────
st.set_page_config(page_title="Global Malnutrition Analysis", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

# ── CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Source+Sans+3:wght@300;400;500;600;700;800&display=swap');
*, *::before, *::after { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"] {
        background:#f5faff; font-family:'Source Sans 3',sans-serif; color:#14324d;
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:#ffffff;border-right:1px solid #d7e3f3;}
[data-testid="stSidebarContent"]{padding:1rem .8rem;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding:0!important;max-width:100%!important;}
.stTabs [data-baseweb="tab-list"]{background:linear-gradient(180deg, #ffffff 0%, #f8fbff 100%);border-bottom:2px solid #2f80ed !important;gap:0;padding:1.2rem 1.5rem;position:sticky !important;top:0 !important;z-index:9999 !important;box-shadow:0 2px 8px rgba(47,128,237,0.15) !important;display:flex !important;justify-content:center !important;align-items:center !important;flex-wrap:wrap;width:100vw;margin-left:calc(-50vw + 50%);margin-right:calc(-50vw + 50%);padding-left:calc(50vw - 50%);padding-right:calc(50vw - 50%);}
.stTabs [data-baseweb="tab"]{background:transparent;border:none !important;border-bottom:none !important;
    border-radius:0;color:#5c728b;font-size:.95rem !important;font-weight:600 !important;padding:1rem 2rem !important;font-family:'Plus Jakarta Sans',sans-serif !important;text-transform:uppercase;letter-spacing:0.5px;transition:all 0.3s ease;}
.stTabs [data-baseweb="tab"]:hover{color:#2f80ed !important;background:#eaf4ff !important;border-radius:4px;}
.stTabs [aria-selected="true"]{background:transparent !important;border-bottom:none !important;border-top:3px solid #2f80ed !important;color:#0d47a1 !important;font-weight:800 !important;}
.stTabs [data-baseweb="tab-panel"]{padding:0;}
[data-testid="stSelectbox"]>div>div,[data-testid="stMultiSelect"]>div>div{
        background:#f8fbff;border:1px solid #d7e3f3;border-radius:8px;color:#14324d;}
[data-testid="stSelectbox"] label,[data-testid="stMultiSelect"] label,
.stSlider label{color:#5c728b!important;font-size:.78rem!important;}
[data-testid="metric-container"]{background:#ffffff;border:1px solid #d7e3f3;border-radius:12px;padding:1rem 1.2rem;}
[data-testid="stMetricValue"]{font-size:1.5rem!important;color:#14324d!important;}
[data-testid="stMetricLabel"]{color:#5c728b!important;font-size:.75rem!important;}
[data-testid="stDownloadButton"] button{background:#eaf4ff;border:1px solid #c9dcf3;
    color:#2f80ed;font-size:.78rem;border-radius:8px;}
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────
PLT = dict(template="plotly_white", paper_bgcolor="#ffffff",
                     plot_bgcolor="#f5faff", margin=dict(t=30,b=30,l=40,r=20),
                     font=dict(family="Source Sans 3",size=12,color="#14324d"))

BLUE="#3b82f6"; GREEN="#10b981"; RED="#ef4444"; AMBER="#f59e0b"; PURPLE="#8b5cf6"
PALETTE=[BLUE,GREEN,RED,AMBER,PURPLE,"#06b6d4","#f97316"]

def section(title, subtitle=""):
    sub = f'<span style="color:#1565c0;font-size:.78rem;font-weight:500;margin-left:.8rem;font-family:\'Source Sans 3\',sans-serif;text-transform:uppercase;letter-spacing:0.5px">{subtitle}</span>' if subtitle else ""
    st.markdown(f"""<div style="display:flex;align-items:center;margin:2rem 0 1rem;
    padding-bottom:.8rem;border-bottom:2px solid #2f80ed">
    <div style="width:4px;height:22px;background:linear-gradient(180deg, #2f80ed 0%, #1565c0 100%);border-radius:2px;margin-right:.8rem"></div>
    <span style="font-size:1.12rem;font-weight:800;color:#0d47a1;font-family:'Plus Jakarta Sans',sans-serif;letter-spacing:-0.02em;text-transform:capitalize">{title}</span>{sub}</div>""",
    unsafe_allow_html=True)

def insight(txt):
    st.markdown(f"""<div style="background:#eef6ff;border-left:3px solid #2f80ed;border-radius:0 8px 8px 0;
    padding:.7rem 1rem;margin:.5rem 0;font-size:.8rem;color:#5c728b;line-height:1.6">{txt}</div>""",
    unsafe_allow_html=True)

def kpi_card(label, value, sub, color, tooltip=""):
    title_attr = f'title="{tooltip}"' if tooltip else ''
    return f"""<div style="background:#ffffff;border:2px solid {color};border-radius:12px;
    padding:1.2rem 1.3rem;border-top:4px solid {color};box-shadow:0 2px 6px rgba(47,128,237,0.1);cursor:help" {title_attr}>
    <div style="font-size:.75rem;color:#1565c0;font-weight:700;text-transform:uppercase;letter-spacing:0.5px">{label}</div>
    <div style="font-size:1.65rem;font-weight:800;color:{color};line-height:1.1;margin:.4rem 0;font-family:'Plus Jakarta Sans',sans-serif">{value}</div>
    <div style="font-size:.73rem;color:#0d47a1;font-weight:500">{sub}</div></div>"""

def info_panel(rows_data, title=""):
    html = f'<div style="background:#ffffff;border:1px solid #d7e3f3;border-radius:12px;padding:1.1rem 1.2rem">'
    if title: html += f'<div style="color:#5c728b;font-size:.72rem;margin-bottom:.6rem">{title}</div>'
    for lbl, val, c in rows_data:
        html += f"""<div style="display:flex;justify-content:space-between;padding:.35rem 0;border-bottom:1px solid #d7e3f3">
        <span style="color:#5c728b;font-size:.76rem">{lbl}</span>
        <span style="color:{c};font-size:.79rem;font-weight:500">{val}</span></div>"""
    html += "</div>"
    return html

# ── Load & Clean ───────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load():
    FILE = "JME_Country_Estimates_March_2026.xlsx"
    sp = pd.read_excel(FILE, sheet_name="Stunting Prevalence")
    sn = pd.read_excel(FILE, sheet_name="Stunting Numbers Affected")
    op = pd.read_excel(FILE, sheet_name="Overweight Prevalence")
    for frame in [sp,sn,op]:
        for c in frame.columns[5:]:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")

    base = sp[["Country or Area","ISO Code","Year",
               "Both Sexes - Point Estimates","Both Sexes - Lower Limit",
               "Both Sexes - Upper Limit","Male - Point Estimate",
               "Female - Point Estimate"]].copy()
    base.columns = ["Country","ISO","Year","Stunt","Lower","Upper","Male","Female"]

    nums = sn[["Country or Area","Year","Both Sexes - Point Estimates"]].rename(
        columns={"Country or Area":"Country","Both Sexes - Point Estimates":"Num"})
    nums["Num"] = pd.to_numeric(nums["Num"], errors="coerce")

    owt = op[["Country or Area","Year","Both Sexes - Point Estimates"]].rename(
        columns={"Country or Area":"Country","Both Sexes - Point Estimates":"Overwt"})
    owt["Overwt"] = pd.to_numeric(owt["Overwt"], errors="coerce")

    df = base.merge(nums[["Country","Year","Num"]], on=["Country","Year"], how="left")\
             .merge(owt[["Country","Year","Overwt"]], on=["Country","Year"], how="left")

    # Remove ~40 all-null countries
    mask = df.groupby("Country")["Stunt"].transform(lambda x: x.notna().any())
    df = df[mask].copy()

    # Derived variables
    df["Gender_Gap"]    = df["Male"] - df["Female"]
    df["CI_Width"]      = df["Upper"] - df["Lower"]
    df["Double_Burden"] = df["Stunt"] + df["Overwt"]

    def risk_fn(p):
        if pd.isna(p): return np.nan
        return "Very High" if p>=30 else ("High" if p>=20 else ("Medium" if p>=10 else "Low"))
    df["Risk"] = df["Stunt"].apply(risk_fn)
    return df.reset_index(drop=True)

df = load()
COUNTRIES = sorted(df["Country"].unique().tolist())

# ── Sidebar ────────────────────────────────────────────────────
VIEW_OPTIONS = ["Global"] + COUNTRIES


def build_view_df(selection):
    if selection == "Global":
        global_df = df.groupby("Year", as_index=False).agg({
            "Stunt": "mean",
            "Lower": "mean",
            "Upper": "mean",
            "Male": "mean",
            "Female": "mean",
            "Num": "sum",
            "Overwt": "mean",
        })
        global_df["Country"] = "Global"
        global_df["ISO"] = "GLB"
        global_df["Gender_Gap"] = global_df["Male"] - global_df["Female"]
        global_df["CI_Width"] = global_df["Upper"] - global_df["Lower"]
        global_df["Double_Burden"] = global_df["Stunt"] + global_df["Overwt"]

        def risk_fn(p):
            if pd.isna(p):
                return np.nan
            return "Very High" if p>=30 else ("High" if p>=20 else ("Medium" if p>=10 else "Low"))

        global_df["Risk"] = global_df["Stunt"].apply(risk_fn)
        return global_df[["Country","ISO","Year","Stunt","Lower","Upper","Male","Female",
                          "Num","Overwt","Gender_Gap","CI_Width","Double_Burden","Risk"]].sort_values("Year")

    return df[df["Country"]==selection].dropna(subset=["Stunt"]).sort_values("Year").copy()

with st.sidebar:
    st.markdown("""<div style="padding:.5rem 0 1.2rem">
    <div style="font-size:1.25rem;font-weight:800;color:#0d47a1;font-family:'Plus Jakarta Sans',sans-serif;letter-spacing:-0.02em">📊 Global Malnutrition Analysis</div>
    <div style="font-size:.75rem;color:#1565c0;margin-top:.3rem;font-weight:600">Child Nutrition Analytics · Spring 2026</div>
    </div>""", unsafe_allow_html=True)

    country = st.selectbox("Select Country", VIEW_OPTIONS,
                           index=VIEW_OPTIONS.index("Pakistan") if "Pakistan" in VIEW_OPTIONS else 0)
    pred_yr = st.slider("Forecast horizon", 2025, 2035, 2030)

    cdf = build_view_df(country)
    last = cdf.iloc[-1] if len(cdf) else None

    st.markdown("---")
    if last is not None:
        st.markdown(f'<div style="font-size:.72rem;color:#5c728b;margin-bottom:.5rem">'
                    f'{country} · Latest ({int(last.Year)})</div>', unsafe_allow_html=True)
        rows = [
            ("Stunting",      f"{last.Stunt:.1f}%",                               BLUE),
            ("Overweight",    f"{last.Overwt:.1f}%" if pd.notna(last.Overwt) else "N/A", AMBER),
            ("Gender Gap",    f"{last.Gender_Gap:.2f}%" if pd.notna(last.Gender_Gap) else "N/A", PURPLE),
            ("Double Burden", f"{last.Double_Burden:.1f}" if pd.notna(last.Double_Burden) else "N/A", RED),
            ("CI Width",      f"{last.CI_Width:.1f}%" if pd.notna(last.CI_Width) else "N/A", GREEN),
        ]
        st.markdown(info_panel(rows), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""<div style="font-size:.7rem;color:#5c728b;line-height:1.7">
    <b style="color:#14324d">Dataset:</b> WHO/UNICEF/World Bank<br>
    <b style="color:#14324d">Countries:</b> {df['Country'].nunique()} (cleaned)<br>
    <b style="color:#14324d">Years:</b> 2000–2024 &nbsp;|&nbsp; <b style="color:#14324d">Data Points:</b> {len(df)}<br>
    <b style="color:#14324d">Variables:</b> 7 (V1–V7)
    </div>""", unsafe_allow_html=True)

# ── Top bar ────────────────────────────────────────────────────
st.markdown(f"""<div style="background:linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);border-bottom:3px solid #2f80ed;
padding:1.2rem 1.8rem;display:flex;align-items:center;justify-content:space-between;border-radius:8px;margin:0.5rem 1rem;">
<div>
    <span style="font-size:1.35rem;font-weight:800;color:#0d47a1;font-family:'Plus Jakarta Sans',sans-serif;letter-spacing:-0.03em">Global Malnutrition Analysis</span>
    <span style="font-size:.78rem;color:#1565c0;margin-left:1rem;font-weight:600;font-family:'Source Sans 3',sans-serif;">📊 JME March 2026 · WHO / UNICEF / World Bank</span>
</div>
<div style="font-size:.85rem;color:#0d47a1;background:#ffffff;padding:.5rem 1.2rem;border-radius:25px;border:2px solid #2f80ed;font-weight:700;font-family:'Plus Jakarta Sans',sans-serif;box-shadow:0 2px 8px rgba(47,128,237,0.15);">
  📍 {country.upper()} &nbsp;·&nbsp; Forecast → {pred_yr}
</div>
</div>""", unsafe_allow_html=True)

# ── Global KPIs ────────────────────────────────────────────────
df24 = df[df["Year"]==2024].dropna(subset=["Stunt"])
df00 = df[df["Year"]==2000].dropna(subset=["Stunt"])
pak24 = cdf[cdf["Year"]==2024]["Stunt"]
pak_v = f"{pak24.values[0]:.1f}%" if len(pak24) else "N/A"

cols = st.columns(5)
num_affected = int(df24['Num'].sum())
kpis_data = [
    ("Countries tracked",       f"{df['Country'].nunique()}",            "After removing 40 no-data nations", BLUE, "Total number of countries in cleaned dataset"),
    ("Global avg stunting 2024",f"{df24['Stunt'].mean():.1f}%",         f"▼ from {df00['Stunt'].mean():.1f}% in 2000", GREEN, "Mean stunting prevalence across all 161 countries"),
    ("Children affected 2024",  f"{num_affected:,.0f}",        "Actual count across 161 countries", RED, "Total number of children affected by stunting globally"),
    (f"{country} 2024 stunting", pak_v,                                  "Latest point estimate with 95% CI", AMBER, f"Most recent stunting rate for {country}"),
    ("Avg gender gap 2024",     f"{df24['Gender_Gap'].mean():.2f}%",    "Boys > girls in 100% of obs", PURPLE, "Average difference between male and female stunting rates"),
]
for col, (lbl,val,sub,c,tooltip) in zip(cols, kpis_data):
    with col:
        st.markdown(kpi_card(lbl,val,sub,c,tooltip), unsafe_allow_html=True)

st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════
T1,T2,T3,T4 = st.tabs(["📊  Graphs & Tables","📐  Descriptive Stats & CI",
                        "🎲  Probability","🔮  Predictions"])

PD = "0 1.5rem 1.5rem"  # inner padding

# ══════════════════════════════════════════════════════════════
# TAB 1
# ══════════════════════════════════════════════════════════════
with T1:
    st.markdown(f"<div style='padding:{PD}'>", unsafe_allow_html=True)

    # Line chart
    section("Stunting & Overweight Trend", f"{country} · 2000–2024 with 95% CI")
    fig = go.Figure()
    # CI shaded band
    fig.add_trace(go.Scatter(
        x=list(cdf["Year"])+list(cdf["Year"][::-1]),
            marker=dict(color="#b7d8ff", size=8, line=dict(color="#5ba7ff",width=1)),
        fill="toself", fillcolor="rgba(59,130,246,0.1)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=cdf["Year"], y=cdf["Stunt"],
        mode="lines+markers", name="Stunting %",
        line=dict(color=BLUE,width=2.5), marker=dict(size=5)))
    owt_c = cdf.dropna(subset=["Overwt"])
    if len(owt_c):
        fig.add_trace(go.Scatter(x=owt_c["Year"], y=owt_c["Overwt"],
            mode="lines+markers", name="Overweight %",
            line=dict(color=AMBER,width=2,dash="dot"), marker=dict(size=4)))
    fig.add_vline(x=2024.5, line_dash="dash", line_color="#d0d0d0",
                  annotation_text="Latest", annotation_font_color="#888",
                  annotation_position="top")
    fig.update_layout(**PLT, height=360, xaxis_title="Year", yaxis_title="Prevalence (%)",
                      legend=dict(orientation="h",y=-0.18))
    st.plotly_chart(fig, use_container_width=True)
    insight(f"Shaded band = 95% CI from JME dataset. Vertical line marks the latest data point (2024). "  
            f"CI growing wider in recent years → increasing estimation uncertainty.")

    # Histogram + Pie side by side
    section("Global Distribution & Risk Breakdown (2024)")
    c1, c2 = st.columns([3,2])
    with c1:
        st.markdown('<div style="color:#94a3b8;font-size:.82rem;font-weight:500;margin-bottom:.4rem">Histogram — 161 countries</div>', unsafe_allow_html=True)
        mu_g = df24["Stunt"].mean(); sig_g = df24["Stunt"].std()
        x_n = np.linspace(df24["Stunt"].min(), df24["Stunt"].max(), 200)
        y_n = stats.norm.pdf(x_n, mu_g, sig_g) * len(df24) * (df24["Stunt"].max()-df24["Stunt"].min())/25
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(x=df24["Stunt"], nbinsx=25,
            marker_color=BLUE, opacity=0.75, name="Countries"))
        fig2.add_trace(go.Scatter(x=x_n, y=y_n, mode="lines",
            name="Normal curve", line=dict(color=RED,width=2,dash="dash")))
        if len(pak24):
            fig2.add_vline(x=pak24.values[0], line_color=AMBER, line_width=2,
                annotation_text=country, annotation_font_color=AMBER, annotation_position="top")
        fig2.update_layout(**PLT, height=290, xaxis_title="Stunting %",
                           yaxis_title="Count", legend=dict(orientation="h",y=-0.22))
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        st.markdown('<div style="color:#94a3b8;font-size:.82rem;font-weight:500;margin-bottom:.4rem">Pie — WHO Risk Categories</div>', unsafe_allow_html=True)
        rc = df24["Risk"].value_counts().reindex(["Low","Medium","High","Very High"]).dropna()
        fig3 = go.Figure(go.Pie(labels=rc.index, values=rc.values, hole=0.42,
            marker_colors=["#10b981","#f59e0b","#f97316","#ef4444"],
            textinfo="label+percent"))
        fig3.update_layout(**PLT, height=290, legend=dict(orientation="h",y=-0.15))
        st.plotly_chart(fig3, use_container_width=True)

    # Box plot
    section("Box Plot — Stunting Distribution by Year (Global)")
    ev5 = df[df["Year"].isin([2000,2005,2010,2015,2020,2024])].dropna(subset=["Stunt"])
    fig4 = go.Figure()
    for yr in [2000,2005,2010,2015,2020,2024]:
        vals = ev5[ev5["Year"]==yr]["Stunt"]
        fig4.add_trace(go.Box(y=vals, name=str(yr), marker_color=BLUE,
                              opacity=0.75, boxmean=True))
    fig4.update_layout(**PLT, height=300, yaxis_title="Stunting %", showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)
    insight("Box shows IQR (middle 50% of countries). Line = median. X = mean. "
            "Whiskers extend to min/max excluding outliers. "
            "Global median is falling — but the upper tail stays high.")

    # Scatter
    section("Scatter — Stunting vs Overweight by Country (2024)")
    sc24 = df[df["Year"]==2024].dropna(subset=["Stunt","Overwt"])
    others_ = sc24[sc24["Country"]!=country]
    sel_sc_ = cdf[cdf["Year"]==2024][["Country","Stunt","Overwt"]].dropna(subset=["Stunt","Overwt"])
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=others_["Stunt"], y=others_["Overwt"], mode="markers",
        name="Other countries", text=others_["Country"],
        marker=dict(color="#b7d8ff", size=8, line=dict(color="#5ba7ff",width=1)),
        hovertemplate="<b>%{text}</b><br>Stunting: %{x:.1f}%<br>Overweight: %{y:.1f}%"))
    if len(sel_sc_):
        fig5.add_trace(go.Scatter(x=sel_sc_["Stunt"], y=sel_sc_["Overwt"],
            mode="markers+text", text=[country], textposition="top right",
            marker=dict(color=RED,size=14,symbol="star"), name=f"★ {country}",
            hovertemplate=f"<b>{country}</b><br>Stunting: %{{x:.1f}}%<br>Overweight: %{{y:.1f}}%"))
    m5,b5 = np.polyfit(sc24["Stunt"], sc24["Overwt"], 1)
    xr5 = np.linspace(sc24["Stunt"].min(), sc24["Stunt"].max(), 100)
    fig5.add_trace(go.Scatter(x=xr5, y=m5*xr5+b5, mode="lines",
        name=f"Trend (slope={m5:.3f})", line=dict(color=PURPLE,width=1.5,dash="dash")))
    fig5.add_vline(x=sc24["Stunt"].median(), line_dash="dot", line_color="#374151")
    fig5.add_hline(y=sc24["Overwt"].median(), line_dash="dot", line_color="#374151")
    fig5.update_layout(**PLT, height=370, xaxis_title="Stunting %", yaxis_title="Overweight %",
                       legend=dict(orientation="h",y=-0.2))
    st.plotly_chart(fig5, use_container_width=True)
    insight(f"Dotted lines = medians (quadrant dividers). Countries top-right = dual crisis. "
            f"<b>★ Star = {country}.</b> Regression slope = {m5:.3f} — "
            f"{'slight negative' if m5<0 else 'slight positive'} correlation.")

    # Summary table
    section(f"Data Table — {country}")
    tbl_cols = ["Year","Stunt","Lower","Upper","Male","Female","Overwt","Num","Gender_Gap","CI_Width","Double_Burden","Risk"]
    tbl_lbl  = ["Year","Stunting %","CI Lower","CI Upper","Male %","Female %","Overweight %","Num ('000)","Gender Gap","CI Width","Double Burden","Risk"]
    tbl = cdf[tbl_cols].copy(); tbl.columns = tbl_lbl
    st.dataframe(tbl.round(2).set_index("Year"), use_container_width=True, height=320)
    st.download_button("⬇ Download CSV", tbl.to_csv(index=False), f"{country}_nutrition.csv","text/csv")
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 2
# ══════════════════════════════════════════════════════════════
with T2:
    st.markdown(f"<div style='padding:{PD}'>", unsafe_allow_html=True)

    all_data = cdf.dropna(subset=["Stunt"]).sort_values("Year")

    section(f"Descriptive Statistics — {country}", "Full dataset 2000–2024")

    def make_desc(data, label):
        s = data["Stunt"].dropna()
        if len(s)<2: return None
        mode_v = float(s.mode().iloc[0]) if len(s.mode()) else np.nan
        return {"Metric":"Overall","N":len(s),"Mean":round(s.mean(),3),"Median":round(s.median(),3),
                "Mode":round(mode_v,3),"Std Dev":round(s.std(),3),"Variance":round(s.var(),3),
                "Min":round(s.min(),3),"Max":round(s.max(),3),"Range":round(s.max()-s.min(),3),
                "Q1":round(s.quantile(.25),3),"Q3":round(s.quantile(.75),3),
                "IQR":round(s.quantile(.75)-s.quantile(.25),3),
                "Skewness":round(s.skew(),4),"Kurtosis":round(s.kurt(),4)}

    rows_ = [r for r in [make_desc(cdf,"Full Data")] if r]
    if rows_:
        st.dataframe(pd.DataFrame(rows_).set_index("Metric").T, use_container_width=True)

    section("All 7 Variables — Global Descriptive Statistics")
    vm = {"Stunt":"V1 Stunting %","Gender_Gap":"V3 Gender Gap","Num":"V4 Num Affected",
          "Overwt":"V5 Overweight %","CI_Width":"V6 CI Width","Double_Burden":"V7 Double Burden"}
    gd = []
    for col_k, lbl in vm.items():
        s = df[col_k].dropna()
        gd.append({"Variable":lbl,"Mean":round(s.mean(),3),"Median":round(s.median(),3),
                   "Std Dev":round(s.std(),3),"Min":round(s.min(),3),"Max":round(s.max(),3),
                   "Skewness":round(s.skew(),4)})
    st.dataframe(pd.DataFrame(gd).set_index("Variable"), use_container_width=True)

    section(f"95% Confidence Interval — {country}")
    ci_c, ci_info = st.columns([3,2])
    with ci_c:
        fig_ci = go.Figure()
        fig_ci.add_trace(go.Scatter(
            x=list(cdf["Year"])+list(cdf["Year"][::-1]),
            y=list(cdf["Upper"])+list(cdf["Lower"][::-1]),
            fill="toself", fillcolor="rgba(59,130,246,0.12)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
        fig_ci.add_trace(go.Scatter(x=cdf["Year"], y=cdf["Stunt"],
            mode="lines+markers", name="Point estimate",
            line=dict(color=BLUE,width=2.5), marker=dict(size=5)))
        fig_ci.add_vline(x=2024.5, line_dash="dash", line_color="#d0d0d0")
        fig_ci.update_layout(**PLT, height=280, yaxis_title="Stunting %",
                             legend=dict(orientation="h",y=-0.22))
        st.plotly_chart(fig_ci, use_container_width=True)

    with ci_info:
        r24 = cdf[cdf["Year"]==2024]; r00 = cdf[cdf["Year"]==2000]
        if len(r24) and len(r00):
            lo_,hi_,pt_ = r24["Lower"].values[0], r24["Upper"].values[0], r24["Stunt"].values[0]
            w24 = hi_-lo_; w00 = r00["Upper"].values[0]-r00["Lower"].values[0]
            st.markdown(info_panel([
                ("Point estimate 2024", f"{pt_:.2f}%", BLUE),
                ("95% CI 2024", f"[{lo_:.1f}%, {hi_:.1f}%]", "#94a3b8"),
                ("CI width 2000", f"{w00:.1f}%", GREEN),
                ("CI width 2024", f"{w24:.1f}%", RED if w24>w00 else GREEN),
                ("Interpretation", "Wider = less certain", "#475569"),
            ], f"{country} · CI Summary"), unsafe_allow_html=True)

    section("Correlation Matrix")
    corr_cols = ["Stunt","Gender_Gap","Num","Overwt","CI_Width","Double_Burden"]
    corr_lbls = ["Stunting","Gender Gap","Num Affected","Overweight","CI Width","Double Burden"]
    corr_m = df[corr_cols].dropna().corr().round(3)
    corr_m.index = corr_m.columns = corr_lbls
    fig_corr = px.imshow(corr_m, text_auto=True, color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, template="plotly_white", height=360, aspect="auto")
    fig_corr.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#f5faff",
                           margin=dict(t=20,b=20,l=10,r=10),
                           font=dict(family="Source Sans 3",size=11))
    st.plotly_chart(fig_corr, use_container_width=True)
    insight("Strong <b>negative correlation</b> between Stunting and Overweight globally confirms "
            "the double burden effect — as countries develop, stunting falls but overweight rises.")
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 3
# ══════════════════════════════════════════════════════════════
with T3:
    st.markdown(f"<div style='padding:{PD}'>", unsafe_allow_html=True)
    data_dist = df24["Stunt"].dropna().values
    mu_g = data_dist.mean(); sig_g = data_dist.std()

    section("Probability Distribution — Global Stunting 2024")
    d1, d2 = st.columns([3,2])
    with d1:
        x_n = np.linspace(data_dist.min(), data_dist.max(), 300)
        y_n = stats.norm.pdf(x_n, mu_g, sig_g)
        fig_pd = go.Figure()
        fig_pd.add_trace(go.Histogram(x=data_dist, nbinsx=28, histnorm="probability density",
            marker_color=BLUE, opacity=0.65, name="Empirical"))
        fig_pd.add_trace(go.Scatter(x=x_n, y=y_n, mode="lines",
            name="Normal PDF", line=dict(color=RED,width=2.5)))
        if len(pak24):
            fig_pd.add_vline(x=pak24.values[0], line_color=AMBER, line_width=2,
                annotation_text=country, annotation_font_color=AMBER, annotation_position="top right")
        fig_pd.update_layout(**PLT, height=310, xaxis_title="Stunting %",
                             yaxis_title="Probability Density", legend=dict(orientation="h",y=-0.22))
        st.plotly_chart(fig_pd, use_container_width=True)

    with d2:
        sk = stats.skew(data_dist)
        st.markdown(info_panel([
            ("Mean μ",          f"{mu_g:.3f}%",   "#14324d"),
            ("Std Dev σ",       f"{sig_g:.3f}%",  "#14324d"),
            ("Skewness",        f"{sk:.4f}",       AMBER),
            ("Distribution",    "Right-skewed; not normal", AMBER),
        ], "DISTRIBUTION SUMMARY"), unsafe_allow_html=True)

        insight(f"Distribution is <b>right-skewed (skewness={sk:.2f})</b>. Most countries cluster below 20%, "
            f"and a long right tail of high-burden countries pulls the mean above the median. "
            f"Key finding for your report.")

    section("Probability Calculator & CDF")
    pc_a, pc_b = st.columns([2,3])
    with pc_a:
        threshold = st.slider("Stunting threshold (%)", 5, 60, 30)
        direction = st.radio("P(Stunting is):", ["Above threshold","Below threshold"])
    with pc_b:
        p_above = float((data_dist > threshold).mean())
        p_val   = p_above if "Above" in direction else 1-p_above
        z_score = (threshold - mu_g) / sig_g
        n_c     = int(p_val * len(data_dist))
        op_sym  = ">" if "Above" in direction else "≤"
        st.markdown(f"""<div style="background:#ffffff;border:1px solid #d7e3f3;
        border-radius:12px;padding:1.1rem 1.3rem">
        <div style="color:#5c728b;font-size:.72rem;margin-bottom:.5rem">PROBABILITY RESULT</div>
        <div style="font-size:2rem;font-weight:700;color:{BLUE}">{p_val:.1%}</div>
        <div style="color:#5c728b;font-size:.8rem;margin:.2rem 0 .7rem">
        P(Stunting {op_sym} {threshold}%) across 161 countries</div>
        <div style="color:#5c728b;font-size:.76rem;line-height:1.7">
        ≈ <b style="color:#14324d">{n_c}</b> of {len(data_dist)} countries<br>
        Z-score = <b style="color:#14324d">{z_score:.3f}</b><br>
        Normal approx P(Z) = <b style="color:#14324d">{stats.norm.cdf(z_score):.4f}</b>
        </div></div>""", unsafe_allow_html=True)

    # CDF
    sd = np.sort(data_dist)
    ecdf_y = np.arange(1, len(sd)+1) / len(sd)
    fig_cdf = go.Figure()
    fig_cdf.add_trace(go.Scatter(x=sd, y=ecdf_y, mode="lines", name="Empirical CDF",
        line=dict(color=BLUE,width=2.5)))
    fig_cdf.add_trace(go.Scatter(x=sd, y=stats.norm.cdf(sd,mu_g,sig_g), mode="lines",
        name="Normal CDF", line=dict(color=RED,width=2,dash="dash")))
    fig_cdf.add_vline(x=threshold, line_dash="dot", line_color=AMBER,
                      annotation_text=f"{threshold}%", annotation_font_color=AMBER)
    fig_cdf.update_layout(**PLT, height=280, xaxis_title="Stunting %",
                          yaxis_title="Cumulative Probability", legend=dict(orientation="h",y=-0.22))
    st.plotly_chart(fig_cdf, use_container_width=True)

    # Z-Score
    section(f"Z-Score — {country} vs Global")
    if len(pak24):
        cval = float(pak24.values[0])
        z_c  = (cval - mu_g) / sig_g
        pct  = float(stats.percentileofscore(data_dist, cval))
        zc1, zc2 = st.columns(2)
        with zc1:
            st.markdown(f"""<div style="background:#ffffff;border:1px solid #d7e3f3;
            border-radius:12px;padding:1.1rem 1.2rem">
            <div style="color:#5c728b;font-size:.72rem;margin-bottom:.4rem">{country.upper()} · 2024</div>
            <div style="font-size:1.7rem;font-weight:700;color:{AMBER}">Z = {z_c:.3f}</div>
            <div style="color:#5c728b;font-size:.8rem;margin:.2rem 0 .7rem">
            Stunting = {cval:.1f}% &nbsp;·&nbsp; Global mean = {mu_g:.1f}%</div>
            <div style="color:#5c728b;font-size:.76rem;line-height:1.7">
            <b style="color:#14324d">{pct:.1f}th percentile</b> globally<br>
            {'Above' if z_c>0 else 'Below'} average by <b style="color:#14324d">{abs(cval-mu_g):.1f}</b> pp
            </div></div>""", unsafe_allow_html=True)
        with zc2:
            df24_z = df24.copy()
            df24_z["Z"] = (df24_z["Stunt"] - mu_g) / sig_g
            top_z = pd.concat([df24_z.nlargest(7,"Z"), df24_z.nsmallest(7,"Z")])
            selected_2024 = cdf[cdf["Year"]==2024][["Country","Stunt"]].dropna().copy()
            if len(selected_2024):
                selected_2024["Z"] = (selected_2024["Stunt"] - mu_g) / sig_g
                if country not in top_z["Country"].values:
                    top_z = pd.concat([top_z, selected_2024])
            figZ = px.bar(top_z.sort_values("Z"), x="Z", y="Country", orientation="h",
                          color="Z", color_continuous_scale="RdBu_r", template="plotly_white", height=300)
            figZ.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#f5faff",
                               margin=dict(t=10,b=10,l=10,r=20),
                               coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(figZ, use_container_width=True)
            # Build full Z-score table for 2024 and provide download
            full_z = df24[["Country","Stunt"]].dropna().copy()
            full_z["Z"] = (full_z["Stunt"] - mu_g) / sig_g
            full_z["Percentile"] = full_z["Stunt"].apply(lambda x: float(stats.percentileofscore(df24["Stunt"].dropna(), x)))
            full_z = full_z.sort_values("Z", ascending=False)
            csv = full_z.to_csv(index=False)
            st.download_button("⬇ Download full Z-score table (2024)", csv, file_name="z_scores_2024.csv", mime="text/csv")
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# TAB 4 — PREDICTIONS
# ══════════════════════════════════════════════════════════════
with T4:
    st.markdown(f"<div style='padding:{PD}'>", unsafe_allow_html=True)

    train_df = cdf.dropna(subset=["Stunt"]).sort_values("Year")
    test_df = pd.DataFrame()  # no split needed
    future   = np.arange(2000, pred_yr+1)

    if len(train_df) < 3:
        st.warning(f"Not enough data for {country}.")
    else:
        # ── P1 ────────────────────────────────────────────────
        section("Prediction 1 — Time-Series Forecasting", f"Full data 2000–2024 → Forecast {pred_yr}")
        X_tr = train_df["Year"].values.reshape(-1,1); y_tr = train_df["Stunt"].values
        X_te = train_df["Year"].values.reshape(-1,1);  y_te = train_df["Stunt"].values
        lin  = LinearRegression().fit(X_tr, y_tr)
        Xf   = future.reshape(-1,1)

        figP1 = go.Figure()
        figP1.add_trace(go.Scatter(
            x=list(cdf["Year"])+list(cdf["Year"][::-1]),
            y=list(cdf["Upper"])+list(cdf["Lower"][::-1]),
            fill="toself", fillcolor="rgba(59,130,246,0.08)",
            line=dict(color="rgba(0,0,0,0)"), name="95% CI", hoverinfo="skip"))
        figP1.add_trace(go.Scatter(x=cdf["Year"], y=cdf["Stunt"],
            mode="markers+lines", name="Actual",
            line=dict(color=BLUE,width=2.5), marker=dict(size=5)))
        figP1.add_trace(go.Scatter(x=future, y=lin.predict(Xf), mode="lines",
            name=f"Linear fit",
            line=dict(color=RED,width=2,dash="dash")))
        figP1.add_vline(x=2024.5, line_dash="dot", line_color="#d0d0d0",
                        annotation_text="Latest", annotation_font_color="#888")
        figP1.update_layout(**PLT, height=380, xaxis_title="Year", yaxis_title="Stunting %",
                            legend=dict(orientation="h",y=-0.18))
        st.plotly_chart(figP1, use_container_width=True)

        slope = lin.coef_[0]
        y_int = lin.intercept_
        p_lin = float(lin.predict([[pred_yr]])[0])
        mc1,mc2,mc3 = st.columns(3)
        for col_m,(lbl,val,sub,c,tooltip) in zip([mc1,mc2,mc3],[
            ("Slope (linear)",             f"{slope:+.3f}%/yr",          "Annual change rate", BLUE, f"Rate of stunting change per year. Negative = improving, Positive = worsening. Calculated as: {slope:+.4f}"),
            (f"Y-Intercept",                f"{y_int:.1f}%",              "Model intercept value", GREEN, f"Predicted stunting % at Year 0 based on linear regression fit: {y_int:.2f}%"),
            (f"Forecast → {pred_yr}",      f"{p_lin:.1f}%",              "Predicted stunting rate", RED, f"Linear model projects stunting will be {p_lin:.1f}% by {pred_yr} for {country}"),
        ]):
            with col_m:
                st.markdown(kpi_card(lbl,val,sub,c,tooltip), unsafe_allow_html=True)
        insight(f"<b>Method:</b> Linear & polynomial fit on all available {len(train_df)} data points. "
                f"{country} changes at <b>{slope:+.3f}%/yr</b>. "
                f"{'Improving ✅' if slope<0 else 'Worsening ⚠️'}. ")

        # ── P2 ────────────────────────────────────────────────
        section("Prediction 2 — Gender Gap Forecast", "Male vs Female stunting · Who's more affected?")
        gap_df = cdf.dropna(subset=["Gender_Gap","Male","Female"])
        if len(gap_df)>=5:
            X_g = gap_df["Year"].values.reshape(-1,1); y_g = gap_df["Gender_Gap"].values
            mg  = LinearRegression().fit(X_g, y_g)
            gap_preds = mg.predict(future.reshape(-1,1))
            
            # Fit separate lines for Male and Female
            X_m = gap_df["Year"].values.reshape(-1,1); y_m = gap_df["Male"].values
            X_f = gap_df["Year"].values.reshape(-1,1); y_f = gap_df["Female"].values
            m_male = LinearRegression().fit(X_m, y_m)
            m_female = LinearRegression().fit(X_f, y_f)
            
            figG = go.Figure()
            figG.add_trace(go.Scatter(x=gap_df["Year"], y=gap_df["Male"],
                mode="lines+markers", name="Male stunting %",
                line=dict(color=BLUE,width=2.5), marker=dict(size=5)))
            figG.add_trace(go.Scatter(x=gap_df["Year"], y=gap_df["Female"],
                mode="lines+markers", name="Female stunting %",
                line=dict(color=PURPLE,width=2.5), marker=dict(size=5)))
            # Add forecast dotted lines
            figG.add_trace(go.Scatter(x=future, y=m_male.predict(future.reshape(-1,1)),
                mode="lines", name="Male forecast",
                line=dict(color=BLUE,width=2,dash="dash")))
            figG.add_trace(go.Scatter(x=future, y=m_female.predict(future.reshape(-1,1)),
                mode="lines", name="Female forecast",
                line=dict(color=PURPLE,width=2,dash="dash")))
            figG.add_vline(x=2024.5, line_dash="dot", line_color="#374151")
            figG.update_layout(**PLT, height=320, yaxis_title="%",
                               legend=dict(orientation="h",y=-0.2))
            st.plotly_chart(figG, use_container_width=True)
            gap_now = float(gap_df.iloc[-1]["Gender_Gap"])
            gap_pred= float(mg.predict([[pred_yr]])[0])
            insight(f"Boys are <b>more stunted than girls in 100% of all global observations</b>. "
                    f"{country} current gap: <b>{gap_now:.2f}%</b> → predicted {pred_yr}: <b>{gap_pred:.2f}%</b> "
                    f"({'narrowing ✅' if mg.coef_[0]<0 else 'widening ⚠️'}). "
                    f"Slope = {mg.coef_[0]:+.4f}%/year.")

        # ── P3 ────────────────────────────────────────────────
        section("Prediction 3 — Country Improvement Rankings", "Annual rate of change · All countries")
        @st.cache_data(show_spinner=False)
        def build_rankings(pred_y):
            ranks = []
            for cn in COUNTRIES:
                sub = df[df["Country"]==cn].dropna(subset=["Stunt"]).sort_values("Year")
                if len(sub)<8: continue
                Xr = sub["Year"].values.reshape(-1,1); yr_ = sub["Stunt"].values
                m_ = LinearRegression().fit(Xr,yr_)
                pred_ = float(m_.predict([[pred_y]])[0])
                r2_val = r2_score(yr_, m_.predict(Xr))
                r2_val = max(0, min(1, r2_val))  # Clamp to [0, 1]
                ranks.append({
                    "Country":cn, "Slope (%/yr)":round(m_.coef_[0],3),
                    "R²":round(r2_val,4),
                    f"Pred {pred_y}%":round(pred_,1),
                    f"WHO <10% by {pred_y}":"✅" if pred_<=10 else "❌",
                    "Direction":"▼ Improving" if m_.coef_[0]<0 else "▲ Worsening"})
            return pd.DataFrame(ranks).sort_values("Slope (%/yr)")

        ranks_df = build_rankings(pred_yr)
        r3a, r3b = st.columns(2)
        with r3a:
            st.markdown("**Top 10 fastest improving**")
            st.dataframe(ranks_df.head(10).set_index("Country"), use_container_width=True, height=270)
        with r3b:
            st.markdown("**10 slowest / worsening**")
            st.dataframe(ranks_df.tail(10).iloc[::-1].set_index("Country"), use_container_width=True, height=270)
        who_met = (ranks_df[f"Pred {pred_yr}%"]<=10).sum()
        best = ranks_df.iloc[0]; worst = ranks_df.iloc[-1]
        insight(f"<b>{who_met}</b> countries predicted to meet WHO target (&lt;10%) by {pred_yr}. "
                f"Fastest improver: <b>{best['Country']}</b> ({best['Slope (%/yr)']:+.3f}%/yr). "
                f"Most concerning: <b>{worst['Country']}</b> ({worst['Slope (%/yr)']:+.3f}%/yr).")

        # ── P4 ────────────────────────────────────────────────
        section("Prediction 4 — WHO Risk Classification", "2024 current vs predicted risk tier")
        @st.cache_data(show_spinner=False)
        def build_risk(pred_y):
            rp=[]
            def rc_(p): return "Very High" if p>=30 else ("High" if p>=20 else ("Medium" if p>=10 else "Low"))
            for cn in COUNTRIES:
                sub=df[df["Country"]==cn].dropna(subset=["Stunt"]).sort_values("Year")
                if len(sub)<8: continue
                m_=LinearRegression().fit(sub["Year"].values.reshape(-1,1), sub["Stunt"].values)
                pred_=float(m_.predict([[pred_y]])[0])
                cur_r=sub[sub["Year"]==2024]["Stunt"]; cur_r=sub.tail(1)["Stunt"] if not len(cur_r) else cur_r
                cur=float(cur_r.values[0])
                rp.append({"Country":cn,"2024 Risk":rc_(cur),f"{pred_y} Risk":rc_(pred_),
                           "2024 %":round(cur,1),f"Pred {pred_y}%":round(pred_,1)})
            return pd.DataFrame(rp)
        risk_df = build_risk(pred_yr)
        order_r=["Low","Medium","High","Very High"]; clrs_r=["#10b981","#f59e0b","#f97316","#ef4444"]
        r4a,r4b = st.columns(2)
        for col_r,(data_r,title_r) in zip([r4a,r4b],[
            (risk_df["2024 Risk"].value_counts(),"Risk Distribution 2024"),
            (risk_df[f"{pred_yr} Risk"].value_counts(),f"Predicted Risk {pred_yr}")]):
            with col_r:
                vals_=[data_r.get(o,0) for o in order_r]
                figRK=go.Figure(go.Pie(labels=order_r,values=vals_,hole=0.42,
                    marker_colors=clrs_r,textinfo="label+value+percent",pull=[0,0,0.03,0.07]))
                figRK.update_layout(**PLT,height=280,title=dict(text=title_r,font=dict(size=12)))
                st.plotly_chart(figRK,use_container_width=True)
        vh_now = risk_df["2024 Risk"].value_counts().get("Very High",0)
        vh_pred= risk_df[f"{pred_yr} Risk"].value_counts().get("Very High",0)
        insight(f"Very High risk countries: <b>{vh_now}</b> in 2024 → <b>{vh_pred}</b> predicted by {pred_yr}. "
                f"Countries changing risk tier = {len(risk_df[risk_df['2024 Risk']!=risk_df[f'{pred_yr} Risk']])}. "
                f"Each tier = WHO threshold: Low &lt;10%, Medium 10–20%, High 20–30%, Very High &gt;30%.")

        # ── P5 ────────────────────────────────────────────────
        section("Prediction 5 — Double Burden Detection", "Quadrant analysis: who faces BOTH crises?")
        sc=df[df["Year"]==2024].dropna(subset=["Stunt","Overwt"]).copy()
        s_m=sc["Stunt"].median(); o_m=sc["Overwt"].median()
        def quad_(r):
            hs=r["Stunt"]>=s_m; ho=r["Overwt"]>=o_m
            if hs and ho: return "Q4 Dual Crisis"
            if hs: return "Q1 High Stunting"
            if ho: return "Q3 High Overweight"
            return "Q2 Low Burden"
        sc["Quad"]=sc.apply(quad_,axis=1)
        qc={"Q4 Dual Crisis":RED,"Q1 High Stunting":AMBER,"Q3 High Overweight":PURPLE,"Q2 Low Burden":GREEN}
        figDB=go.Figure()
        for q,qcol in qc.items():
            sqq=sc[sc["Quad"]==q]
            figDB.add_trace(go.Scatter(x=sqq["Stunt"],y=sqq["Overwt"],mode="markers",name=q,
                text=sqq["Country"],marker=dict(color=qcol,size=8,opacity=0.75),
                hovertemplate="<b>%{text}</b><br>Stunting:%{x:.1f}%<br>Overweight:%{y:.1f}%"))
        sel_db=sc[sc["Country"]==country]
        if len(sel_db):
            figDB.add_trace(go.Scatter(x=sel_db["Stunt"],y=sel_db["Overwt"],
                mode="markers+text",text=[country],textposition="top right",
                marker=dict(color="white",size=14,symbol="star",line=dict(color=BLUE,width=2)),
                name=f"★ {country}"))
        figDB.add_vline(x=s_m,line_dash="dot",line_color="#374151",
                        annotation_text=f"Median stunt {s_m:.1f}%")
        figDB.add_hline(y=o_m,line_dash="dot",line_color="#374151",
                        annotation_text=f"Median overwt {o_m:.1f}%")
        figDB.update_layout(**PLT,height=400,xaxis_title="Stunting %",yaxis_title="Overweight %",
                            legend=dict(orientation="h",y=-0.18))
        st.plotly_chart(figDB,use_container_width=True)
        q4_n=len(sc[sc["Quad"]=="Q4 Dual Crisis"])
        c_quad=sel_db["Quad"].values[0] if len(sel_db) else "N/A"
        insight(f"<b>{q4_n} countries</b> in Q4 Dual Crisis (high stunting AND high overweight). "
                f"{country} → <b>{c_quad}</b>. "
                f"Q4 countries need two opposite nutrition interventions simultaneously — the most complex challenge.")

        # ── P6 ────────────────────────────────────────────────
        section("Prediction 6 — CI Significance Analysis", "Is the observed improvement statistically real?")
        p6a, p6b = st.columns([3,2])
        with p6a:
            figCI2=go.Figure()
            figCI2.add_trace(go.Bar(x=cdf["Year"],y=cdf["CI_Width"],
                marker_color=BLUE,opacity=0.7,name="CI Width"))
            figCI2.update_layout(**PLT,height=270,xaxis_title="Year",yaxis_title="CI Width (%)",
                                 showlegend=False)
            st.plotly_chart(figCI2,use_container_width=True)
        with p6b:
            r24_=cdf[cdf["Year"]==2024]
            if len(r24_):
                lo_,hi_,pt_=r24_["Lower"].values[0],r24_["Upper"].values[0],r24_["Stunt"].values[0]
                w_=hi_-lo_
                chng=float(cdf.tail(5)["Stunt"].mean())-float(cdf.head(5)["Stunt"].mean())
                is_sig=abs(chng)>w_
                sig_txt="✅ Significant" if is_sig else "⚠️ Within CI margin"
                st.markdown(info_panel([
                    ("2024 CI",       f"[{lo_:.1f}%, {hi_:.1f}%]",        BLUE),
                    ("CI Width",      f"{w_:.1f}%",                        RED if w_>8 else GREEN),
                    ("Total change",  f"{chng:+.1f}%",                     GREEN if chng<0 else RED),
                    ("Verdict",       sig_txt,                              GREEN if is_sig else AMBER),
                ], f"{country} · Significance Test"), unsafe_allow_html=True)

        insight("For a change to be <b>statistically significant</b>, its magnitude must exceed the CI width. "
                "A large CI (poor survey data) can mask real improvement — the point estimate may fall "
                "but if CI is wide, we can't confidently confirm progress at 95% confidence.")

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""<div style="text-align:center;color:#5c728b;font-size:.71rem;
padding:1rem 0;border-top:1px solid #d7e3f3;margin-top:1rem">
Probability & Statistics Semester Project · Spring 2026 · WHO/UNICEF/World Bank JME March 2026 · Python + Streamlit
</div>""", unsafe_allow_html=True)
