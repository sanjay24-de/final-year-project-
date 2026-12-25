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
.block-container {max-width: 1440px; padding: 1.5rem 2.2rem 3rem 2.2rem; margin: 0 auto;}
.card {background:#131d3a; border:1px solid #243157; border-left:5px solid #6366f1; border-radius:14px; padding:1rem 1.2rem; min-height:110px; display:flex; flex-direction:column; justify-content:center;}
.card .lbl {font-size:.8rem; color:#9ca3af;}
.card .val {font-size:1.9rem; font-weight:700; color:#fff; line-height:1.35;}
.pill {display:inline-block; padding:.1rem .6rem; border-radius:8px; font-size:.75rem; width:fit-content; margin-top:.2rem;}
.pill.good {background:rgba(16,185,129,.2); color:#34d399;}
.pill.bad {background:rgba(239,68,68,.2); color:#f87171;}
.pill.warn {background:rgba(245,158,11,.2); color:#fbbf24;}
.sub {color:#9ca3af; margin-top:-.6rem; margin-bottom:1rem;}
.pcard {background:#131d3a; border:1px solid #243157; border-radius:12px; padding:.9rem 1rem; margin-bottom:.8rem; min-height:125px;}
.pcard .pname {font-weight:700; color:#fff;} .pcard .pcat {color:#818cf8; font-size:.85rem;}
.pcard .pprice {color:#34d399; font-weight:700; font-size:1.15rem;} .pcard .pscore {color:#9ca3af; font-size:.75rem;}

/* Professional Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1226 0%, #080d1c 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.18);
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.35rem 1rem 1.5rem 1rem;
}
.sb-brand {
    display: flex;
    align-items: center;
    gap: .65rem;
    padding: .2rem .25rem .4rem .25rem;
}
.sb-logo {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 65%, #10b981 180%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    box-shadow: 0 8px 20px rgba(79, 70, 229, 0.35);
}
.sb-brand-name {
    font-size: 1.15rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.15;
}
.sb-brand-tag {
    font-size: .75rem;
    color: #9ca3af;
}
.usercard {
    background: rgba(19, 29, 58, 0.85);
    border: 1px solid #283763;
    border-radius: 13px;
    padding: .75rem .9rem;
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: .5rem;
    margin: .6rem 0 .9rem 0;
}
.usercard .u-name {font-weight: 600; font-size: .92rem; color: #f9fafb;}
.usercard .u-sub {font-size: .73rem; color: #9ca3af;}
.role-badge {
    font-size: .7rem;
    font-weight: 600;
    padding: .2rem .55rem;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(129, 140, 248, 0.35);
    color: #c7d2fe;
    white-space: nowrap;
}
.sb-section {
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: #64748b;
    padding: .25rem .45rem .35rem .45rem;
}
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: .22rem;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    position: relative;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: .52rem .75rem !important;
    margin: 0 !important;
    cursor: pointer;
    transition: background .15s ease, border-color .15s ease, transform .12s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(99, 102, 241, 0.1);
    border-color: rgba(129, 140, 248, 0.22);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.24) 0%, rgba(79, 70, 229, 0.1) 100%);
    border-color: rgba(129, 140, 248, 0.45);
    box-shadow: inset 3px 0 0 #6366f1;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    color: #cbd5e1 !important;
    font-size: .89rem !important;
}
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background: rgba(19, 29, 58, 0.9);
    color: #e2e8f0;
    border: 1px solid #2b3b6b;
    border-radius: 10px;
    padding: .55rem .85rem;
    font-weight: 600;
    transition: all .15s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(239, 68, 68, 0.16);
    border-color: rgba(248, 113, 113, 0.5);
    color: #fecaca;
}

/* Auth screen styling (scoped strictly to form submit buttons) */
.stApp:has(.auth-hero) {
    background:
        radial-gradient(900px 520px at 12% 10%, rgba(99, 102, 241, 0.18), transparent 60%),
        radial-gradient(760px 480px at 88% 85%, rgba(16, 185, 129, 0.12), transparent 58%),
        linear-gradient(180deg, #070c1b 0%, #0b1226 100%);
}
.auth-hero {
    background: linear-gradient(145deg, rgba(19, 29, 58, 0.92), rgba(11, 18, 38, 0.96));
    border: 1px solid rgba(129, 140, 248, 0.25);
    border-radius: 20px;
    padding: 2rem 1.9rem;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.4);
}
.auth-badge {
    display: inline-flex;
    align-items: center;
    font-size: .74rem;
    font-weight: 600;
    letter-spacing: .04em;
    text-transform: uppercase;
    color: #c7d2fe;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(129, 140, 248, 0.32);
    padding: .25rem .7rem;
    border-radius: 999px;
    margin-bottom: .9rem;
}
.auth-title {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.2;
    margin: 0 0 .6rem 0;
}
.auth-copy {
    color: #9ca3af;
    font-size: .95rem;
    line-height: 1.55;
    margin-bottom: 1.4rem;
}
.auth-pills {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: .75rem;
}
.auth-metric {
    background: rgba(9, 15, 33, 0.72);
    border: 1px solid rgba(55, 72, 122, 0.6);
    border-radius: 12px;
    padding: .8rem .95rem;
}
.auth-metric b {display: block; color: #f9fafb; font-size: .9rem;}
.auth-metric span {color: #9ca3af; font-size: .78rem;}
.auth-card-head {
    background: linear-gradient(160deg, rgba(20, 31, 62, 0.96), rgba(13, 21, 44, 0.98));
    border: 1px solid rgba(129, 140, 248, 0.24);
    border-top: 4px solid #6366f1;
    border-radius: 18px 18px 0 0;
    padding: 1.35rem 1.5rem .85rem 1.5rem;
}
.auth-card-head h3 {margin: 0; color: #fff; font-size: 1.28rem; font-weight: 700;}
.auth-card-head p {margin: .25rem 0 0 0; color: #9ca3af; font-size: .85rem;}
.stApp:has(.auth-hero) div[data-testid="stForm"] {
    background: rgba(15, 24, 50, 0.92);
    border: 1px solid rgba(129, 140, 248, 0.22);
    border-top: none;
    border-radius: 0 0 18px 18px;
    padding: 1rem 1.5rem 1.4rem 1.5rem;
}
.stApp:has(.auth-hero) button[data-testid="stBaseButton-formSubmit"] {
    width: 100%;
    background: linear-gradient(90deg, #6366f1 0%, #4f46e5 100%);
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: .65rem 1rem;
    font-weight: 600;
}
.stApp:has(.auth-hero) button[data-testid="stBaseButton-formSubmit"]:hover {
    background: linear-gradient(90deg, #4f46e5 0%, #4338ca 100%);
    color: #ffffff;
}
.role-label {
    font-size: .85rem;
    color: #e5e7eb;
    font-weight: 500;
    margin-bottom: .35rem;
}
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

def style(fig, h=380, pie=False):
    if pie:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=h,
            margin=dict(l=10, r=140, t=20, b=10),
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02, title=None, font=dict(size=12))
        )
        fig.update_traces(textposition="inside", textinfo="percent")
    else:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=h,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None)
        )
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
        for u, p, r in [("admin", "admin123", "Admin"), ("user", "user123", "User")]:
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
    st.markdown("<br>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.15, 1], gap="large")
    with left_col:
        st.markdown(
            f'<div class="auth-hero">'
            f'<div class="auth-badge">📈 RetailCast AI · Hybrid XAI Suite</div>'
            f'<div class="auth-title">Decision intelligence built for retail velocity.</div>'
            f'<div class="auth-copy">Monitor revenue trajectories, audit SHAP feature drivers, segment RFM cohorts, '
            f'and catch stock-out risks inside one unified workspace.</div>'
            f'<div class="auth-pills">'
            f'<div class="auth-metric"><b>LSTM-GRU + XGBoost</b><span>Stacked residual forecasting</span></div>'
            f'<div class="auth-metric"><b>Global & Local SHAP</b><span>Transparent daily attribution</span></div>'
            f'<div class="auth-metric"><b>{int(meta["customers"]):,} Customers</b><span>RFM & item-item similarity</span></div>'
            f'<div class="auth-metric"><b>Role-Based Vault</b><span>SQLite + bcrypt protection</span></div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with right_col:
        auth_tab_in, auth_tab_up, auth_tab_rst = st.tabs(["🔐 Sign In", "✨ Sign Up", "🔑 Reset Password"])
        with auth_tab_in:
            st.markdown(
                '<div class="auth-card-head">'
                '<h3>Welcome back</h3>'
                '<p>Authenticate with your workspace credentials</p>'
                '</div>',
                unsafe_allow_html=True
            )
            with st.form("login"):
                u = st.text_input("Username", placeholder="e.g. admin or user")
                p = st.text_input("Password", type="password", placeholder="Enter your password")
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
        with auth_tab_up:
            st.markdown(
                '<div class="auth-card-head">'
                '<h3>Create workspace account</h3>'
                '<p>Pick your access role and create an account</p>'
                '</div>',
                unsafe_allow_html=True
            )
            with st.form("signup"):
                nu = st.text_input("Choose username", placeholder="e.g. priyanka")
                st.markdown('<div class="role-label">Account role</div>', unsafe_allow_html=True)
                role_choice = st.radio(
                    "Account role",
                    ["User", "Admin"],
                    horizontal=True,
                    label_visibility="collapsed",
                    captions=["Forecasts & analytics", "Full access + Admin Panel"],
                )
                npw = st.text_input("Create password", type="password", placeholder="Minimum 6 characters")
                cpw = st.text_input("Confirm password", type="password", placeholder="Re-enter password")
                reg_ok = st.form_submit_button("Create Account")
            if reg_ok:
                clean_u = nu.strip()
                if not clean_u or len(npw) < 6:
                    st.error("Enter a username and a password of at least 6 characters.")
                elif npw != cpw:
                    st.error("Passwords do not match.")
                else:
                    try:
                        con = db()
                        con.execute("INSERT INTO users (username,password_hash,role,created_at) VALUES (?,?,?,?)",
                                    (clean_u, bcrypt.hashpw(npw.encode(), bcrypt.gensalt()), role_choice, now()))
                        con.commit(); con.close()
                        st.session_state.user = {"name": clean_u, "role": role_choice}
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("That username already exists.")
        with auth_tab_rst:
            st.markdown(
                '<div class="auth-card-head">'
                '<h3>Change password</h3>'
                '<p>Verify your current credentials to update your password</p>'
                '</div>',
                unsafe_allow_html=True
            )
            with st.form("reset_pw"):
                ru = st.text_input("Username", placeholder="Existing account username")
                cur_pw = st.text_input("Current password", type="password", placeholder="Current password")
                new_pw = st.text_input("New password", type="password", placeholder="Minimum 6 characters")
                cnf_pw = st.text_input("Confirm new password", type="password", placeholder="Re-enter new password")
                rst_ok = st.form_submit_button("Update Password")
            if rst_ok:
                clean_ru = ru.strip()
                if not clean_ru or len(new_pw) < 6:
                    st.error("Enter a valid username and a new password of at least 6 characters.")
                elif new_pw != cnf_pw:
                    st.error("New passwords do not match.")
                else:
                    con = db()
                    row = con.execute("SELECT password_hash FROM users WHERE username=?", (clean_ru,)).fetchone()
                    if row and bcrypt.checkpw(cur_pw.encode(), row[0]):
                        new_hash = bcrypt.hashpw(new_pw.encode(), bcrypt.gensalt())
                        con.execute("UPDATE users SET password_hash=? WHERE username=?", (new_hash, clean_ru))
                        con.commit(); con.close()
                        st.success("Password updated. You can now sign in.")
                    else:
                        con.close()
                        st.error("Username or current password is incorrect.")
    st.stop()

user = st.session_state.user

# ---------------- SIDEBAR ----------------
st.sidebar.markdown(
    '<div class="sb-brand">'
    '<div class="sb-logo">📈</div>'
    '<div><div class="sb-brand-name">RetailCast AI</div>'
    '<div class="sb-brand-tag">XAI Sales Suite</div></div>'
    '</div>',
    unsafe_allow_html=True
)
st.sidebar.markdown(
    f'<div class="usercard">'
    f'<div><div class="u-name">🛡️ {html.escape(user["name"])}</div>'
    f'<div class="u-sub">Active session</div></div>'
    f'<span class="role-badge">{html.escape(user["role"])}</span>'
    f'</div>',
    unsafe_allow_html=True
)
st.sidebar.markdown('<div class="sb-section">Workspace</div>', unsafe_allow_html=True)
pages = ["📊 Dashboard", "🔮 Sales Forecasting", "🧠 Explainability", "🏆 Model Comparison", "🎯 Customer Segments",
         "🛍️ Recommendations", "📦 Inventory & Demand", "🚨 KPI Alerts"]
if user["role"] == "Admin":
    pages.append("⚙️ Admin Panel")
page = st.sidebar.radio("Navigate", pages, label_visibility="collapsed")
st.sidebar.markdown("---")
if st.sidebar.button("🚪 Sign Out"):
    st.session_state.user = None
    st.rerun()

# ================= DASHBOARD =================
if page == "📊 Dashboard":
    title("📊 Sales Dashboard")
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

    l, r = st.columns([1.4, 1])
    with l:
        st.markdown("### 📈 Daily revenue trend")
        ma = daily.set_index("Date")["Revenue"].rolling(7).mean()
        tr = cur.set_index("Date")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tr.index, y=tr["Revenue"], name="Revenue", fill="tozeroy", line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=tr.index, y=ma.reindex(tr.index), name="7-day MA", line=dict(color=AMBER, dash="dot")))
        st.plotly_chart(style(fig, 380), use_container_width=True)
    with r:
        st.markdown("### 🧺 Revenue by category")
        c = D["cat"]
        c = c[c["Date"].isin(cur["Date"])].groupby("Category")["Revenue"].sum().sort_values(ascending=False).reset_index()
        st.plotly_chart(style(px.pie(c, names="Category", values="Revenue", hole=0.55), 380, pie=True), use_container_width=True)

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
    st.plotly_chart(style(fig, 420), use_container_width=True)
    st.caption("Saturdays and the Christmas closure (24 Dec to 3 Jan) are forecast as closed days, as in the previous year. "
               "The band is approximate, based on the model's past errors.")

    l, r = st.columns(2)
    with l:
        st.markdown("### 📋 Forecast table")
        tbl = pd.DataFrame({"Date": fut["Date"].dt.date, "Day": fut["Date"].dt.strftime("%a"),
                            "Forecast": fut["Forecast"].round(0), "Lower": fut["Lower"].round(0),
                            "Upper": fut["Upper"].round(0),
                            "Status": np.where(fut["Forecast"] > 0, "Open", "Closed")})
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        st.download_button("⬇️ Download forecast (CSV)", tbl.to_csv(index=False), f"forecast_{metric.lower()}.csv", "text/csv")
    with r:
        st.markdown("### 🔍 What drives this forecast (top 10)")
        g = D["sg"][D["sg"]["Metric"] == metric].nlargest(10, "MeanAbsSHAP").sort_values("MeanAbsSHAP")
        fig = px.bar(x=g["MeanAbsSHAP"] * 100, y=g["Feature"].map(lambda f: FEAT.get(f, f)), orientation="h",
                     color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Average impact (% of recent level)", yaxis_title=None)
        st.plotly_chart(style(fig, 380), use_container_width=True)

# ================= EXPLAINABILITY =================
elif page == "🧠 Explainability":
    title("🧠 Explainability (SHAP)", "Which features drive the forecast, and why one day's prediction came out as it did")
    metric = st.radio("Forecast to explain", ["Revenue", "Customers"], horizontal=True)
    g = D["sg"][D["sg"]["Metric"] == metric].nlargest(12, "MeanAbsSHAP").sort_values("MeanAbsSHAP")
    st.markdown("### 🌍 Global feature importance")
    fig = px.bar(x=g["MeanAbsSHAP"] * 100, y=g["Feature"].map(lambda f: FEAT.get(f, f)), orientation="h",
                 color_discrete_sequence=[BLUE])
    fig.update_layout(xaxis_title="Mean |SHAP| (approx. % change vs recent level)", yaxis_title=None)
    st.plotly_chart(style(fig, 400), use_container_width=True)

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
    st.plotly_chart(style(fig, 400), use_container_width=True)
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
            st.dataframe(t.round(2), hide_index=True, use_container_width=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### MAE and RMSE (lower is better)")
                m = t.melt(id_vars="Model", value_vars=["MAE", "RMSE"])
                st.plotly_chart(style(px.bar(m, x="Model", y="value", color="variable", barmode="group",
                                             color_discrete_sequence=[BLUE, GREEN])), use_container_width=True)
            with c2:
                st.markdown("#### sMAPE % (lower is better)")
                st.plotly_chart(style(px.bar(t, x="Model", y="sMAPE", color_discrete_sequence=[AMBER])), use_container_width=True)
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
        st.plotly_chart(style(px.scatter(r, x="PC1", y="PC2", color="Seg", color_discrete_map=cmap, opacity=0.6)), use_container_width=True)
    with rr:
        st.markdown("### 💰 Revenue by segment")
        st.plotly_chart(style(px.bar(seg, x="Seg", y="Revenue", color="Seg", color_discrete_map=cmap)), use_container_width=True)
    acts = [{"Segment": s, "Suggested action": SEG_ACTIONS[s.split(" (")[0]]} for s in seg["Seg"] if s.split(" (")[0] in SEG_ACTIONS]
    if acts:
        st.markdown("### 🎯 Suggested actions")
        st.dataframe(pd.DataFrame(acts), hide_index=True, use_container_width=True)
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
        st.plotly_chart(style(fig, 320), use_container_width=True)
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
        st.dataframe(out, hide_index=True, use_container_width=True)
        fig = px.bar(out.iloc[::-1], x="Similarity", y="Product", orientation="h", color_discrete_sequence=[GREEN])
        st.plotly_chart(style(fig, 340), use_container_width=True)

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
            st.plotly_chart(style(fig, 420), use_container_width=True)
        with r:
            st.markdown("### 📁 Stock value by category")
            st.plotly_chart(style(px.treemap(inv[inv["Value"] > 0], path=["Category", "Product"], values="Value"), 420), use_container_width=True)
        st.markdown("### All tracked products")
        st.dataframe(inv.sort_values("Coverage_days")[["Product", "Category", "Stock_now", "Pred_demand", "Coverage_days", "Status"]]
                     .rename(columns={"Stock_now": "Stock", "Pred_demand": "Predicted demand (2 wk)", "Coverage_days": "Cover (days)"}),
                     hide_index=True, use_container_width=True)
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
        st.plotly_chart(style(fig, 400), use_container_width=True)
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
                                         color_discrete_map={"Critical": RED, "Warning": AMBER})), use_container_width=True)
        with r:
            st.markdown("### Alert type distribution")
            st.plotly_chart(style(px.pie(al, names="alert_type", hole=0.55), 380, pie=True), use_container_width=True)
        st.markdown("### Alerts")
        view = al if show_res else open_al
        st.dataframe(view[["ref_date", "alert_type", "severity", "message"]].sort_values(["severity", "ref_date"]), hide_index=True, use_container_width=True)
        if st.button("✅ Mark all as resolved"):
            con = db(); con.execute("UPDATE alerts SET resolved=1"); con.commit(); con.close()
            st.rerun()
    else:
        st.info("No alerts yet. Click 'Run KPI Check'.")

# ================= ADMIN PANEL =================
else:
    title("⚙️ Admin Panel")
    t1, t2 = st.tabs(["👥 User Management", "🗄️ Database Stats"])
    with t1:
        con = db(); us = pd.read_sql("SELECT username, role, created_at FROM users", con); con.close()
        st.markdown("### Registered users")
        st.dataframe(us, hide_index=True, use_container_width=True)
        st.markdown("### Add new user")
        with st.form("add_user"):
            nu = st.text_input("Username")
            npw = st.text_input("Password", type="password")
            nr = st.selectbox("Role", ["User", "Admin"])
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
        st.dataframe(files, hide_index=True, use_container_width=True)
