import os, json, sqlite3, html
from datetime import datetime
import bcrypt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="RetailCast AI", page_icon="📈", layout="wide")

DATA, DB = "data", "retailcast.db"
BLUE, GREEN, RED, AMBER, PURPLE = "#6366f1", "#10b981", "#ef4444", "#f59e0b", "#8b5cf6"
SEG_COLORS = {"Champions": BLUE, "Loyal Customers": GREEN, "New Customers": "#38bdf8",
              "At Risk": AMBER, "Lost Customers": RED}
SEG_ACTIONS = {"Champions": "Reward them, early access, protect the relationship",
               "Loyal Customers": "Upsell and loyalty perks",
               "New Customers": "Encourage a second and third order",
               "At Risk": "Win-back offer: they were valuable and are slipping away",
               "Lost Customers": "Low-cost reactivation campaign only"}
FEAT = {"lag1": "Previous trading day", "lag2": "2 trading days ago", "lag3": "3 trading days ago",
        "lag6": "Same weekday last week", "lag12": "12 trading days ago", "std6": "Recent volatility",
        "mom": "Sales momentum", "dow": "Day of week", "dow_sin": "Weekly cycle (sin)",
        "dow_cos": "Weekly cycle (cos)", "lg_pred": "LSTM-GRU temporal signal"}

# ---------------- STYLE ----------------
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem;}
.card {background:#131d3a; border:1px solid #243157; border-left:5px solid #6366f1; border-radius:14px; padding:1rem 1.2rem;}
.card .lbl {font-size:.8rem; color:#9ca3af;}
.card .val {font-size:1.9rem; font-weight:700; color:#fff; line-height:1.35;}
.pill {display:inline-block; padding:.1rem .6rem; border-radius:8px; font-size:.75rem;}
.pill.good {background:rgba(16,185,129,.2); color:#34d399;}
.pill.bad {background:rgba(239,68,68,.2); color:#f87171;}
.pill.warn {background:rgba(245,158,11,.2); color:#fbbf24;}
.sub {color:#9ca3af; margin-top:-.6rem; margin-bottom:1rem;}
.pcard {background:#131d3a; border:1px solid #243157; border-radius:12px; padding:.9rem 1rem; margin-bottom:.8rem;}
.pcard .pname {font-weight:700; color:#fff;} .pcard .pcat {color:#818cf8; font-size:.85rem;}
.pcard .pprice {color:#34d399; font-weight:700; font-size:1.15rem;} .pcard .pscore {color:#9ca3af; font-size:.75rem;}
.usercard {background:#131d3a; border:1px solid #243157; border-radius:12px; padding:.7rem 1rem; color:#fff;}
.usercard span {color:#9ca3af; font-size:.8rem;}
</style>
""", unsafe_allow_html=True)

def title(t, s=""):
    st.markdown(f"# {t}")
    if s: st.markdown(f'<div class="sub">{s}</div>', unsafe_allow_html=True)

def card(label, value, delta=None, up_is_good=True, color=BLUE, note=None):
    d = ""
    if delta is not None and not np.isnan(delta):
        good = (delta >= 0) == up_is_good
        d = f'<span class="pill {"good" if good else "bad"}">{"▲" if delta >= 0 else "▼"} {delta:+.1f}% vs prev period</span>'
    if note: d = f'<span class="pill {note[1]}">{note[0]}</span>'
    st.markdown(f'<div class="card" style="border-left-color:{color}"><div class="lbl">{label}</div>'
                f'<div class="val">{value}</div>{d}</div>', unsafe_allow_html=True)

def money(x):
    return f"£{x/1e6:,.2f}M" if abs(x) >= 1e6 else (f"£{x/1e3:,.1f}K" if abs(x) >= 1e4 else f"£{x:,.0f}")

def style(fig, h=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.12, title=None))
    return fig

def pct(c, p):
    return None if (p is None or p == 0) else 100 * (c - p) / p

# ---------------- DATABASE ----------------
def db(): return sqlite3.connect(DB)
def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def init_db():
    con = db()
    con.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, "
                "password_hash BLOB, role TEXT, created_at TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT, alert_type TEXT, "
                "severity TEXT, ref_date TEXT, message TEXT, created_at TEXT, resolved INTEGER DEFAULT 0)")
    con.execute("CREATE TABLE IF NOT EXISTS stock (StockCode TEXT PRIMARY KEY, stock INTEGER, updated_at TEXT)")
    if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        for u, p, r in [("admin", "admin123", "Admin"), ("manager", "manager123", "Manager")]:
            con.execute("INSERT INTO users (username,password_hash,role,created_at) VALUES (?,?,?,?)",
                        (u, bcrypt.hashpw(p.encode(), bcrypt.gensalt()), r, now()))
    con.commit(); con.close()

# ---------------- DATA ----------------
if not os.path.exists(os.path.join(DATA, "meta.json")):
    st.error("Data folder not found. Unzip retailcast_data.zip into a folder named 'data' next to app.py.")
    st.stop()

@st.cache_data
def load_all():
    rd = lambda f, **k: pd.read_csv(os.path.join(DATA, f), **k)
    d = dict(daily=rd("daily.csv", parse_dates=["Date"]), cat=rd("cat_daily.csv", parse_dates=["Date"]),
             products=rd("products.csv", dtype={"StockCode": str}),
             fut=rd("forecast_future.csv", parse_dates=["Date"]), test=rd("forecast_test.csv", parse_dates=["Date"]),
             tables=rd("model_tables.csv"), sg=rd("shap_global.csv"), sl=rd("shap_local.csv", parse_dates=["Date"]),
             rfm=rd("rfm.csv"), inv=rd("inventory.csv", dtype={"StockCode": str}),
             pw=rd("product_weekly.csv", parse_dates=["Week"], dtype={"StockCode": str}))
    d["meta"] = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
    return d

@st.cache_resource
def load_reco():
    M = sparse.load_npz(os.path.join(DATA, "M.npz")).tocsr()
    z = np.load(os.path.join(DATA, "sim.npz"), allow_pickle=False)
    return M, z["sim"].astype("float32"), z["prod_ids"].astype(str), z["cust_ids"]

def seed_stock(inv):
    con = db()
    if con.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 0:
        con.executemany("INSERT INTO stock (StockCode, stock, updated_at) VALUES (?,?,?)",
                        [(r.StockCode, int(r.Stock_now), now()) for r in inv.itertuples()])
        con.commit()
    con.close()

def inventory_table(weeks=2):
    con = db(); stk = pd.read_sql("SELECT StockCode, stock FROM stock", con); con.close()
    inv = D["inv"].drop(columns=["Stock_now"]).merge(stk.rename(columns={"stock": "Stock_now"}), on="StockCode")
    inv["Pred_demand"] = inv[[f"Week{i+1}" for i in range(weeks)]].sum(axis=1)
    inv["Coverage_days"] = (inv["Stock_now"] / (inv["Pred_demand"] / (6 * weeks)).clip(lower=0.1)).round(1)
    inv["Status"] = np.select([inv["Stock_now"] == 0, inv["Coverage_days"] < 7, inv["Coverage_days"] < 14],
                              ["Out of Stock", "Critical", "Low"], "OK")
    inv["Value"] = inv["Stock_now"] * inv["Price"]
    return inv

def name_segment(p, med):
    R, F, M = p["Recency"], p["Frequency"], p["Monetary"]
    if R <= 0.5 * med["Recency"] and F >= 3 * med["Frequency"] and M >= 3 * med["Monetary"]: return "Champions"
    if R < med["Recency"] and F >= 1.5 * med["Frequency"] and M >= med["Monetary"]: return "Loyal Customers"
    if R < med["Recency"]: return "New Customers"
    if F >= med["Frequency"] and M >= med["Monetary"]: return "At Risk"
    return "Lost Customers"

@st.cache_data
def segments_for(k):
    r = load_all()["rfm"].copy()
    if k == 4:
        r["Seg"] = r["Segment"]; return r
    Z = StandardScaler().fit_transform(np.log1p(r[["Recency", "Frequency", "Monetary"]]))
    r["Cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
    prof = r.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    med = r[["Recency", "Frequency", "Monetary"]].median()
    names, seen = {}, {}
    for c in prof["Monetary"].sort_values(ascending=False).index:
        base = name_segment(prof.loc[c], med)
        seen[base] = seen.get(base, 0) + 1
        names[c] = base if seen[base] == 1 else f"{base} ({seen[base]})"
    r["Seg"] = r["Cluster"].map(names)
    return r

init_db()
D = load_all()
daily, meta = D["daily"], D["meta"]
last_date = daily["Date"].max()
seed_stock(D["inv"])

# ---------------- LOGIN ----------------
if "user" not in st.session_state:
    st.session_state.user = None

if st.session_state.user is None:
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("## 📈 RetailCast AI")
        st.caption("Explainable retail sales forecasting platform")
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            ok = st.form_submit_button("Sign In")
        if ok:
            con = db()
            row = con.execute("SELECT password_hash, role FROM users WHERE username=?", (u.strip(),)).fetchone()
            con.close()
            if row and bcrypt.checkpw(p.encode(), row[0]):
                st.session_state.user = {"name": u.strip(), "role": row[1]}
                st.rerun()
            else:
                st.error("Invalid username or password")
    st.stop()

user = st.session_state.user

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## 📈 RetailCast AI")
st.sidebar.caption("Real-time analytics and forecasting")
st.sidebar.markdown(f'<div class="usercard">🛡️ <b>{html.escape(user["name"])}</b><br><span>{user["role"]}</span></div>',
                    unsafe_allow_html=True)
pages = ["📊 Dashboard", "🔮 Sales Forecasting", "🧠 Explainability", "🏆 Model Comparison", "🎯 Customer Segments",
         "🛍️ Recommendations", "📦 Inventory & Demand", "🚨 KPI Alerts", "ℹ️ About"]
if user["role"] == "Admin":
    pages.append("⚙️ Admin Panel")
page = st.sidebar.radio("Navigate", pages, label_visibility="collapsed")
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Sign Out"):
    st.session_state.user = None
    st.rerun()

# ================= DASHBOARD =================
if page == "📊 Dashboard":
    title("📊 Sales Dashboard", f"Real transactions from {meta['date_from']} to {meta['date_to']} | {meta['dataset']}")
    PERIODS = {"Last 7 days": 7, "Last 30 days": 30, "Last 90 days": 90, "All time": None}
    period = st.selectbox("Period", list(PERIODS), index=1)
    n = PERIODS[period]
    if n:
        cur = daily[daily["Date"] > last_date - pd.Timedelta(days=n)]
        prv = daily[(daily["Date"] <= last_date - pd.Timedelta(days=n)) & (daily["Date"] > last_date - pd.Timedelta(days=2 * n))]
    else:
        cur, prv = daily, daily.iloc[0:0]
    has_prev = len(prv) > 0
    rev, orders = cur["Revenue"].sum(), cur["Orders"].sum()
    aov = rev / orders if orders else 0
    cust_avg = cur.loc[cur["Customers"] > 0, "Customers"].mean()
    p_rev, p_orders = prv["Revenue"].sum(), prv["Orders"].sum()
    p_aov = p_rev / p_orders if p_orders else 0
    p_cust = prv.loc[prv["Customers"] > 0, "Customers"].mean() if has_prev else 0

    st.markdown("### Key Performance Indicators")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("💰 Revenue", money(rev), pct(rev, p_rev) if has_prev else None)
    with c2: card("🧾 Orders", f"{orders:,.0f}", pct(orders, p_orders) if has_prev else None, color=GREEN)
    with c3: card("👥 Avg daily customers", f"{cust_avg:,.0f}", pct(cust_avg, p_cust) if has_prev else None, color=PURPLE)
    with c4: card("🛒 Avg order value", f"£{aov:,.0f}", pct(aov, p_aov) if has_prev else None, color=AMBER)

    fut = D["fut"]
    f_rev = fut.loc[fut["Metric"] == "Revenue", "Forecast"].sum()
    f_cus = fut.loc[(fut["Metric"] == "Customers") & (fut["Forecast"] > 0), "Forecast"].mean()
    st.markdown("<br>", unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5: card(f"🔮 Forecast revenue, next {meta['horizon_days']} days", money(f_rev), color=GREEN)
    with c6: card("🔮 Forecast customers per trading day", f"{f_cus:,.0f}", color=GREEN)
    st.markdown("---")

    l, r = st.columns([1.6, 1])
    with l:
        st.markdown("### 📈 Daily revenue trend")
        ma = daily.set_index("Date")["Revenue"].rolling(7).mean()
        tr = cur.set_index("Date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tr.index, y=tr["Revenue"], name="Revenue", fill="tozeroy", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=tr.index, y=ma.reindex(tr.index), name="7-day MA", line=dict(color=AMBER, dash="dot")))
        st.plotly_chart(style(fig))
    with r:
        st.markdown("### 🧺 Revenue by category")
        c = D["cat"]
        c = c[c["Date"].isin(cur["Date"])].groupby("Category")["Revenue"].sum().reset_index()
        st.plotly_chart(style(px.pie(c, names="Category", values="Revenue", hole=0.55)))

# ================= SALES FORECASTING =================
elif page == "🔮 Sales Forecasting":
    title("🔮 Sales Forecasting", "Hybrid LSTM-GRU + XGBoost forecast of future daily sales and customers")
    c1, c2, c3 = st.columns(3)
    metric = c1.selectbox("Forecast", ["Revenue", "Customers"])
    horizon = c2.slider("Forecast horizon (days)", 7, 30, 30)
    hist_days = c3.selectbox("History shown", [30, 60, 90], index=1)
    fut = D["fut"][D["fut"]["Metric"] == metric].head(horizon).copy()
    hist = daily[daily["Date"] > last_date - pd.Timedelta(days=hist_days)]
    tb = D["tables"][D["tables"]["Target"] == metric]
    hyb = tb[tb["Model"].str.startswith("Proposed")].iloc[0]
    fmt = (lambda v: f"£{v:,.0f}") if metric == "Revenue" else (lambda v: f"{v:,.1f}")

    m1, m2, m3, m4 = st.columns(4)
    with m1: card("sMAPE (test)", f"{hyb['sMAPE']:.2f}%", color=GREEN)
    with m2: card("MAE", fmt(hyb["MAE"]))
    with m3: card("RMSE", fmt(hyb["RMSE"]), color=PURPLE)
    with m4:
        if metric == "Revenue": card(f"Forecast total ({horizon} days)", money(fut["Forecast"].sum()), color=AMBER)
        else: card("Avg per trading day", f"{fut.loc[fut['Forecast'] > 0, 'Forecast'].mean():,.0f}", color=AMBER)

    st.markdown(f"### 📈 {metric} forecast")
    fo = fut[fut["Forecast"] > 0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fo["Date"], y=fo["Upper"], line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=fo["Date"], y=fo["Lower"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(16,185,129,.18)", name="90% band"))
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist[metric], name="Actual", line=dict(color=BLUE)))
    fig.add_trace(go.Scatter(x=fo["Date"], y=fo["Forecast"], name="Forecast", mode="lines+markers",
                             line=dict(color=GREEN, dash="dot")))
    st.plotly_chart(style(fig, 420))
    st.caption("Saturdays and the Christmas closure (24 Dec to 3 Jan) are forecast as closed days, as in the previous year. "
               "The band is approximate, based on the model's past errors.")

    l, r = st.columns(2)
    with l:
        st.markdown("### 📋 Forecast table")
        tbl = pd.DataFrame({"Date": fut["Date"].dt.date, "Day": fut["Date"].dt.strftime("%a"),
                            "Forecast": fut["Forecast"].round(0), "Lower": fut["Lower"].round(0),
                            "Upper": fut["Upper"].round(0),
                            "Status": np.where(fut["Forecast"] > 0, "Open", "Closed")})
        st.dataframe(tbl, hide_index=True)
        st.download_button("⬇️ Download forecast (CSV)", tbl.to_csv(index=False), f"forecast_{metric.lower()}.csv", "text/csv")
    with r:
        st.markdown("### 🔍 What drives this forecast (top 10)")
        g = D["sg"][D["sg"]["Metric"] == metric].nlargest(10, "MeanAbsSHAP").sort_values("MeanAbsSHAP")
        fig = px.bar(x=g["MeanAbsSHAP"] * 100, y=g["Feature"].map(lambda f: FEAT.get(f, f)), orientation="h",
                     color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Average impact (% of recent level)", yaxis_title=None)
        st.plotly_chart(style(fig, 380))

# ================= EXPLAINABILITY =================
elif page == "🧠 Explainability":
    title("🧠 Explainability (SHAP)", "Which features drive the forecast, and why one day's prediction came out as it did")
    metric = st.radio("Forecast to explain", ["Revenue", "Customers"], horizontal=True)
    g = D["sg"][D["sg"]["Metric"] == metric].nlargest(12, "MeanAbsSHAP").sort_values("MeanAbsSHAP")
    st.markdown("### 🌍 Global feature importance")
    fig = px.bar(x=g["MeanAbsSHAP"] * 100, y=g["Feature"].map(lambda f: FEAT.get(f, f)), orientation="h",
                 color_discrete_sequence=[BLUE])
    fig.update_layout(xaxis_title="Mean |SHAP| (approx. % change vs recent level)", yaxis_title=None)
    st.plotly_chart(style(fig, 400))

    st.markdown("### 🔎 Explain one day's prediction")
    sl = D["sl"][D["sl"]["Metric"] == metric]
    test = D["test"][D["test"]["Metric"] == metric]
    days = [pd.Timestamp(x).date() for x in sorted(sl["Date"].unique())][::-1]
    sel = st.selectbox("Select a trading day from the test period", days)
    rt = test[test["Date"].dt.date == sel].iloc[0]
    err = 100 * (rt["Hybrid"] - rt["Actual"]) / rt["Actual"]
    fmt = (lambda v: f"£{v:,.0f}") if metric == "Revenue" else (lambda v: f"{v:,.0f}")
    a, b, c = st.columns(3)
    with a: card("Actual", fmt(rt["Actual"]))
    with b: card("Hybrid forecast", fmt(rt["Hybrid"]), color=GREEN)
    with c: card("Error", f"{err:+.1f}%", color=AMBER)
    loc = sl[sl["Date"].dt.date == sel].copy()
    loc["Impact"] = loc["SHAP"] * 100
    top = loc.assign(a=loc["Impact"].abs()).nlargest(10, "a").sort_values("Impact")
    fig = go.Figure(go.Bar(x=top["Impact"], y=top["Feature"].map(lambda f: FEAT.get(f, f)), orientation="h",
                           marker_color=[GREEN if v >= 0 else RED for v in top["Impact"]]))
    fig.update_layout(xaxis_title="Impact on this forecast (approx. % vs recent level)")
    st.plotly_chart(style(fig, 400))
    lead = top.iloc[-1] if abs(top.iloc[-1]["Impact"]) >= abs(top.iloc[0]["Impact"]) else top.iloc[0]
    st.info(f"The biggest driver for {sel} was **{FEAT.get(lead['Feature'], lead['Feature'])}**, "
            f"which {'raised' if lead['Impact'] > 0 else 'lowered'} the forecast by about {abs(lead['Impact']):.0f}% "
            f"relative to the recent sales level. Green bars push the forecast up, red bars push it down.")

# ================= MODEL COMPARISON =================
elif page == "🏆 Model Comparison":
    title("🏆 Model Comparison", "Proposed hybrid vs ARIMA, DL (MLP), LSTM, LSTM-GRU and XGBoost on the test period")
    tabs = st.tabs(["💰 Revenue", "👥 Customers"])
    for tab_, tgt in zip(tabs, ["Revenue", "Customers"]):
        with tab_:
            t = D["tables"][D["tables"]["Target"] == tgt].drop(columns="Target").sort_values("RMSE").reset_index(drop=True)
            st.dataframe(t.round(2), hide_index=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### MAE and RMSE (lower is better)")
                m = t.melt(id_vars="Model", value_vars=["MAE", "RMSE"])
                st.plotly_chart(style(px.bar(m, x="Model", y="value", color="variable", barmode="group",
                                             color_discrete_sequence=[BLUE, GREEN])))
            with c2:
                st.markdown("#### sMAPE % (lower is better)")
                st.plotly_chart(style(px.bar(t, x="Model", y="sMAPE", color_discrete_sequence=[AMBER])))
            prop = t[t["Model"].str.startswith("Proposed")].iloc[0]
            rank = int((t["MAE"] < prop["MAE"]).sum()) + 1
            if (t["Model"] == "ARIMA").any():
                ar = t[t["Model"] == "ARIMA"].iloc[0]
                gain = 100 * (ar["MAE"] - prop["MAE"]) / ar["MAE"]
                txt = f"MAE is about {gain:.0f}% lower than ARIMA."
            else:
                txt = ""
            if rank == 1:
                st.success(f"The proposed hybrid has the lowest MAE of all {len(t)} models. {txt}")
            else:
                st.info(f"The proposed hybrid ranks #{rank} of {len(t)} by MAE. {txt} "
                        f"The top machine-learning models are close together on this short test period.")

# ================= CUSTOMER SEGMENTS =================
elif page == "🎯 Customer Segments":
    title("🎯 Customer Segmentation (RFM Analysis)", "Segments customers by Recency, Frequency and Monetary value with KMeans clustering")
    k = st.slider("Number of segments", 2, 6, 4)
    r = segments_for(k)
    seg = (r.groupby("Seg").agg(Customers=("CustomerID", "count"), Recency=("Recency", "mean"), Orders=("Frequency", "mean"),
                                Spend=("Monetary", "mean"), Revenue=("Monetary", "sum"))
             .sort_values("Revenue", ascending=False).reset_index())
    seg["Share"] = 100 * seg["Revenue"] / seg["Revenue"].sum()
    st.markdown("### Segment overview")
    for i in range(0, len(seg), 4):
        cols = st.columns(4)
        for col, (_, s) in zip(cols, seg.iloc[i:i + 4].iterrows()):
            base = s["Seg"].split(" (")[0]
            with col:
                st.markdown(f'<div class="card" style="border-left-color:{SEG_COLORS.get(base, PURPLE)}">'
                            f'<div class="lbl">{html.escape(s["Seg"])}</div><div class="val">{int(s["Customers"]):,}</div>'
                            f'<div class="lbl">customers | {s["Share"]:.1f}% of revenue</div><hr style="margin:.5rem 0;border-color:#243157">'
                            f'<div class="lbl">Avg recency: <b>{s["Recency"]:.0f} days</b><br>Avg orders: <b>{s["Orders"]:.1f}</b><br>'
                            f'Avg spend: <b>£{s["Spend"]:,.0f}</b></div></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    cmap = {s: SEG_COLORS.get(s.split(" (")[0], PURPLE) for s in seg["Seg"]}
    l, rr = st.columns(2)
    with l:
        st.markdown("### 🗺️ Cluster map (PCA)")
        st.plotly_chart(style(px.scatter(r, x="PC1", y="PC2", color="Seg", color_discrete_map=cmap, opacity=0.6)))
    with rr:
        st.markdown("### 💰 Revenue by segment")
        st.plotly_chart(style(px.bar(seg, x="Seg", y="Revenue", color="Seg", color_discrete_map=cmap)))
    acts = [{"Segment": s, "Suggested action": SEG_ACTIONS[s.split(" (")[0]]} for s in seg["Seg"] if s.split(" (")[0] in SEG_ACTIONS]
    if acts:
        st.markdown("### 🎯 Suggested actions")
        st.dataframe(pd.DataFrame(acts), hide_index=True)
    st.download_button("⬇️ Download customers with segments (CSV)",
                       r[["CustomerID", "Recency", "Frequency", "Monetary", "Seg"]].to_csv(index=False),
                       "customer_segments.csv", "text/csv")

# ================= RECOMMENDATIONS =================
elif page == "🛍️ Recommendations":
    title("🛍️ Product Recommendation Engine", "Item-item collaborative filtering based on purchase history (cosine similarity)")
    M, sim, prod_ids, cust_ids = load_reco()
    pidx = {p: i for i, p in enumerate(prod_ids)}
    cidx = {int(c): i for i, c in enumerate(cust_ids)}
    prod = D["products"].set_index("StockCode")
    seg_of = D["rfm"].set_index("CustomerID")["Segment"]
    tab1, tab2 = st.tabs(["👤 Customer Recommendations", "🔗 Similar Products"])
    with tab1:
        c1, c2 = st.columns([3, 1])
        cid = c1.selectbox("Select customer", [int(c) for c in cust_ids],
                           format_func=lambda c: f"Customer {c} ({seg_of.get(c, '?')})")
        nrec = int(c2.number_input("No. of recommendations", 3, 12, 6))
        items = M[cidx[cid]].indices
        st.markdown(f"**Previously purchased {len(items)} unique products.**")
        vec = np.zeros(M.shape[1], dtype="float32"); vec[items] = 1
        s = sim @ vec; s[items] = -1
        top = np.argsort(-s)[:nrec]
        st.markdown(f"### 🎁 Top {nrec} recommendations")
        for i in range(0, len(top), 3):
            cols = st.columns(3)
            for col, j in zip(cols, top[i:i + 3]):
                code = prod_ids[j]
                with col:
                    st.markdown(f'<div class="pcard"><div class="pname">{html.escape(str(prod["Product"].get(code, code)))}</div>'
                                f'<div class="pcat">{html.escape(str(prod["Category"].get(code, "")))}</div>'
                                f'<div class="pprice">£{float(prod["Price"].get(code, 0)):,.2f}</div>'
                                f'<div class="pscore">Match score: {s[j]:.2f}</div></div>', unsafe_allow_html=True)
        fig = px.bar(x=s[top][::-1], y=[str(prod["Product"].get(prod_ids[j], prod_ids[j])) for j in top][::-1],
                     orientation="h", color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Match score", yaxis_title=None)
        st.markdown("### Recommendation scores")
        st.plotly_chart(style(fig, 320))
    with tab2:
        best = int(np.argmax([prod["Revenue"].get(c, 0) for c in prod_ids]))
        c1, c2 = st.columns([3, 1])
        code = c1.selectbox("Select product", list(prod_ids), index=best,
                            format_func=lambda c: f"{prod['Product'].get(c, c)}  [{c}]")
        nsim = int(c2.number_input("How many similar products", 3, 12, 6))
        ss = sim[pidx[code]]
        top = np.argsort(-ss)[:nsim]
        out = pd.DataFrame({"Product": [prod["Product"].get(prod_ids[j], prod_ids[j]) for j in top],
                            "Category": [prod["Category"].get(prod_ids[j], "") for j in top],
                            "Price": [round(float(prod["Price"].get(prod_ids[j], 0)), 2) for j in top],
                            "Similarity": ss[top].round(3)})
        st.dataframe(out, hide_index=True)
        fig = px.bar(out.iloc[::-1], x="Similarity", y="Product", orientation="h", color_discrete_sequence=[GREEN])
        st.plotly_chart(style(fig, 340))

# ================= INVENTORY & DEMAND =================
elif page == "📦 Inventory & Demand":
    title("📦 Inventory & Demand Prediction", "Predicts per-product weekly demand and flags stock-out risks")
    st.warning("The dataset has no stock records, so stock levels are **simulated demo values** (editable below). "
               "The demand forecasts are real model output.")
    starts = pd.to_datetime(meta["demand_week_starts"])
    tab1, tab2 = st.tabs(["📋 Stock Overview", "🔮 Demand Forecast"])
    with tab1:
        inv = inventory_table(2)
        need = inv[inv["Status"] != "OK"]
        c1, c2, c3, c4 = st.columns(4)
        with c1: card("📦 Total products", f"{len(inv)}")
        with c2: card("💷 Inventory value", money(inv["Value"].sum()), color=GREEN)
        with c3: card("⚠️ Needs restock (<14 days)", f"{int(inv['Status'].isin(['Critical', 'Low']).sum())}", color=AMBER)
        with c4: card("🚫 Out of stock", f"{int((inv['Status'] == 'Out of Stock').sum())}", color=RED)
        l, r = st.columns(2)
        with l:
            st.markdown("### 🔴 Lowest stock cover (days)")
            lo = need.nsmallest(12, "Coverage_days").iloc[::-1]
            fig = px.bar(lo, x="Coverage_days", y="Product", orientation="h", color="Status",
                         color_discrete_map={"Critical": RED, "Low": AMBER, "Out of Stock": "#9ca3af"})
            fig.add_vline(x=7, line_dash="dash", line_color=RED)
            st.plotly_chart(style(fig, 420))
        with r:
            st.markdown("### 📁 Stock value by category")
            st.plotly_chart(style(px.treemap(inv[inv["Value"] > 0], path=["Category", "Product"], values="Value"), 420))
        st.markdown("### All tracked products")
        st.dataframe(inv.sort_values("Coverage_days")[["Product", "Category", "Stock_now", "Pred_demand", "Coverage_days", "Status"]]
                     .rename(columns={"Stock_now": "Stock", "Pred_demand": "Predicted demand (2 wk)", "Coverage_days": "Cover (days)"}),
                     hide_index=True)
    with tab2:
        c1, c2 = st.columns([3, 1])
        inv_all = inventory_table(2)
        code = c1.selectbox("Select product", list(inv_all["StockCode"]),
                            format_func=lambda c: f"{inv_all.set_index('StockCode')['Product'][c]}  [{c}]")
        weeks = c2.slider("Forecast weeks", 1, 3, 2)
        inv = inventory_table(weeks)
        row = inv[inv["StockCode"] == code].iloc[0]
        stat = row["Status"]
        pill = {"OK": ("✅ Sufficient", "good"), "Low": ("⚠️ Low", "warn"),
                "Critical": ("🔴 Critical", "bad"), "Out of Stock": ("🚫 Out of stock", "bad")}[stat]
        a, b, c = st.columns(3)
        with a: card("📦 Current stock", f"{int(row['Stock_now']):,} units")
        with b: card(f"📈 Predicted demand ({weeks} wk)", f"{row['Pred_demand']:,.0f} units", color=GREEN)
        with c: card("🗓️ Stock coverage", f"{row['Coverage_days']:.0f} days", color=AMBER, note=pill)
        h = D["pw"][D["pw"]["StockCode"] == code].sort_values("Week").tail(26)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=h["Week"], y=h["Units"], name="Weekly units sold", marker_color=BLUE))
        fv = [row[f"Week{i+1}"] for i in range(weeks)]
        fig.add_trace(go.Scatter(x=starts[:weeks], y=fv, name="Forecast", mode="lines+markers",
                                 line=dict(color=GREEN, dash="dot")))
        st.plotly_chart(style(fig, 400))
        st.caption(f"Week 1 starts {starts[0].strftime('%d %b %Y')} (the first week after the last complete week in the data). "
                   "The model cannot know about the Christmas closure, so use weeks 1 and 2 as the main guide.")
        st.markdown("#### ✏️ Update stock level")
        new = st.number_input("Stock now (units)", 0, 10**7, int(row["Stock_now"]))
        if st.button("💾 Save stock"):
            con = db()
            con.execute("UPDATE stock SET stock=?, updated_at=? WHERE StockCode=?", (int(new), now(), code))
            con.commit(); con.close()
            st.rerun()

# ================= KPI ALERTS =================
elif page == "🚨 KPI Alerts":
    title("🚨 KPI Monitoring & Alerts", "Flags days when sales fall well below the forecast, and products at risk of running out")
    c1, c2, c3 = st.columns(3)
    win = c1.selectbox("Check last", ["7 days", "14 days", "Full test period"])
    thr = c2.slider("Sales deviation threshold (%)", 10, 40, 25)
    show_res = c3.checkbox("Show resolved alerts")
    if st.button("🔄 Run KPI Check"):
        rows, nd = [], {"7 days": 7, "14 days": 14}.get(win)
        for metric, label in [("Revenue", "Revenue below forecast"), ("Customers", "Customers below forecast")]:
            t = D["test"][D["test"]["Metric"] == metric].copy()
            if nd: t = t[t["Date"] > last_date - pd.Timedelta(days=nd)]
            t["dev"] = 100 * (t["Actual"] - t["Hybrid"]) / t["Hybrid"]
            for _, x in t[t["dev"] <= -thr].iterrows():
                sev = "Critical" if x["dev"] <= -1.5 * thr else "Warning"
                fa, ff = (f"£{x['Actual']:,.0f}", f"£{x['Hybrid']:,.0f}") if metric == "Revenue" else (f"{x['Actual']:,.0f}", f"{x['Hybrid']:,.0f}")
                rows.append((label, sev, x["Date"].strftime("%Y-%m-%d"), f"Actual {fa} vs forecast {ff} ({x['dev']:+.1f}%)", now()))
        inv = inventory_table(2)
        for _, x in inv[inv["Status"] != "OK"].iterrows():
            sev = "Warning" if x["Status"] == "Low" else "Critical"
            rows.append(("Low stock", sev, str(last_date.date()),
                         f"{x['Product']}: {int(x['Stock_now'])} in stock, {x['Coverage_days']:.1f} days of cover", now()))
        con = db(); con.execute("DELETE FROM alerts")
        con.executemany("INSERT INTO alerts (alert_type, severity, ref_date, message, created_at) VALUES (?,?,?,?,?)", rows)
        con.commit(); con.close()
        st.success(f"Check complete: {len(rows)} alerts found.")
    con = db(); al = pd.read_sql("SELECT * FROM alerts", con); con.close()
    open_al = al[al["resolved"] == 0]
    st.markdown("### Alert summary")
    a1, a2, a3, a4 = st.columns(4)
    with a1: card("📋 Total alerts", f"{len(al)}")
    with a2: card("🔴 Critical", f"{int((open_al['severity'] == 'Critical').sum())}", color=RED)
    with a3: card("🟡 Warnings", f"{int((open_al['severity'] == 'Warning').sum())}", color=AMBER)
    with a4: card("✅ Resolved", f"{int(al['resolved'].sum())}", color=GREEN)
    if len(al):
        l, r = st.columns(2)
        with l:
            st.markdown("### Alert trend")
            tr = al.groupby(["ref_date", "severity"]).size().reset_index(name="Alerts")
            st.plotly_chart(style(px.bar(tr, x="ref_date", y="Alerts", color="severity",
                                         color_discrete_map={"Critical": RED, "Warning": AMBER})))
        with r:
            st.markdown("### Alert type distribution")
            st.plotly_chart(style(px.pie(al, names="alert_type", hole=0.55)))
        st.markdown("### Alerts")
        view = al if show_res else open_al
        st.dataframe(view[["ref_date", "alert_type", "severity", "message"]].sort_values(["severity", "ref_date"]), hide_index=True)
        if st.button("✅ Mark all as resolved"):
            con = db(); con.execute("UPDATE alerts SET resolved=1"); con.commit(); con.close()
            st.rerun()
    else:
        st.info("No alerts yet. Click 'Run KPI Check'.")

# ================= ABOUT =================
elif page == "ℹ️ About":
    title("ℹ️ About the Project", "Explainable AI-Based Retail Sales Forecasting Using Hybrid Deep Learning")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Transactions (clean)", f"{meta['rows_clean']:,}")
    with c2: card("Customers", f"{meta['customers']:,}", color=GREEN)
    with c3: card("Products", f"{meta['products']:,}", color=PURPLE)
    with c4: card("Total revenue", money(meta["total_revenue"]), color=AMBER)
    st.markdown(f"""
**Dataset:** {meta['dataset']}, {meta['date_from']} to {meta['date_to']}, {meta['countries']} countries.

**Pipeline:** data cleaning → feature engineering (relative lags, rolling statistics, weekly cycle) → hybrid LSTM-GRU + XGBoost
→ SHAP explanations → comparison with ARIMA, DL (MLP) and LSTM using MAE, RMSE and sMAPE.

**Modules:** sales and customer forecasting, RFM customer segmentation (KMeans), item-item recommendations,
product demand and inventory, KPI alerts, role-based access (SQLite + bcrypt).

**Honest limitations**
- The data covers about one year, so yearly seasonality cannot be learned. Forecasts follow the recent level and the weekly cycle.
- Stock levels are simulated, because the dataset has no inventory records.
- Product categories are assigned from keywords in product names.
- Forecasts assume the shop closes on Saturdays and from 24 Dec to 3 Jan, as in the data.
""")

# ================= ADMIN PANEL =================
else:
    title("⚙️ Admin Panel")
    t1, t2 = st.tabs(["👥 User Management", "🗄️ Database Stats"])
    with t1:
        con = db(); us = pd.read_sql("SELECT username, role, created_at FROM users", con); con.close()
        st.markdown("### Registered users")
        st.dataframe(us, hide_index=True)
        st.markdown("### Add new user")
        with st.form("add_user"):
            nu = st.text_input("Username")
            npw = st.text_input("Password", type="password")
            nr = st.selectbox("Role", ["Manager", "Admin"])
            go_ = st.form_submit_button("Create User")
        if go_:
            if not nu.strip() or len(npw) < 6:
                st.error("Enter a username and a password of at least 6 characters.")
            else:
                try:
                    con = db()
                    con.execute("INSERT INTO users (username,password_hash,role,created_at) VALUES (?,?,?,?)",
                                (nu.strip(), bcrypt.hashpw(npw.encode(), bcrypt.gensalt()), nr, now()))
                    con.commit(); con.close()
                    st.success(f"User '{nu.strip()}' created.")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("That username already exists.")
        removable = [u for u in us["username"] if u not in ("admin", user["name"])]
        if removable:
            st.markdown("### Remove a user")
            du = st.selectbox("User to remove", removable)
            if st.button("🗑️ Remove user"):
                con = db(); con.execute("DELETE FROM users WHERE username=?", (du,)); con.commit(); con.close()
                st.rerun()
    with t2:
        con = db()
        cnt = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ["users", "alerts", "stock"]}
        con.close()
        d1, d2, d3, d4 = st.columns(4)
        with d1: card("Users", f"{cnt['users']}")
        with d2: card("Stock records", f"{cnt['stock']}", color=GREEN)
        with d3: card("Alerts", f"{cnt['alerts']}", color=AMBER)
        with d4: card("Database size", f"{os.path.getsize(DB) / 1024:,.0f} KB", color=PURPLE)
        files = pd.DataFrame([(f, round(os.path.getsize(os.path.join(DATA, f)) / 1024, 1)) for f in sorted(os.listdir(DATA))],
                             columns=["Data file", "Size (KB)"])
        st.markdown("### Data files")
        st.dataframe(files, hide_index=True)