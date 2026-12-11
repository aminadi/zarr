import datetime as dt
from urllib.parse import quote
import numpy as np, pandas as pd, requests, feedparser, jdatetime
import streamlit as st, streamlit.components.v1 as components
from sqlalchemy import create_engine, text
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

st.set_page_config("زرسنج", "🟡", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;600;800&display=swap');
html,body,.stApp,.stApp p,.stApp div,.stApp label,.stApp input,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp li{font-family:'Vazirmatn',Tahoma,sans-serif}
.stApp{direction:rtl;text-align:right}
[data-testid="stIconMaterial"]{font-family:'Material Symbols Rounded'!important}
.card{border-radius:14px;padding:16px;margin-bottom:12px;border:1px solid #8884;border-right:8px solid}
.up{border-right-color:#12855a}.down{border-right-color:#c0392b}
.big{font-size:28px;font-weight:800}
.stButton button{width:100%;font-weight:600}
</style>""", unsafe_allow_html=True)

NAMES = {"gold": "طلای ایران (مثقال)", "usdt": "تتر", "ons": "انس جهانی"}
TODAY = (dt.datetime.utcnow() + dt.timedelta(hours=3, minutes=30)).date()
jal = lambda d: jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")

@st.cache_resource
def db():
    try:
        url = st.secrets["DATABASE_URL"]
    except Exception:
        url = "sqlite:///zarsanj.db"
    e = create_engine(url, pool_pre_ping=True)
    with e.begin() as c:
        c.execute(text("CREATE TABLE IF NOT EXISTS preds(made TEXT,target TEXT,market TEXT,prob REAL,base REAL,news REAL)"))
        c.execute(text("CREATE TABLE IF NOT EXISTS trades(id TEXT,day TEXT,side TEXT,entry REAL,qty REAL,exitp REAL)"))
    return e

def q(sql, **p):
    return pd.read_sql(text(sql), db(), params=p)

def run(sql, **p):
    with db().begin() as c:
        c.execute(text(sql), p)

@st.cache_data(ttl=900)
def tgju(slug, div):
    r = requests.get(f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}",
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=20).json()["data"]
    num = lambda s: float(str(s).replace(",", "")) / div
    df = pd.DataFrame([[x[6], num(x[2]), num(x[1]), num(x[3])] for x in r], columns=["date", "high", "low", "close"])
    df["date"] = pd.to_datetime(df.date)
    return df.set_index("date").sort_index().tail(900)

def parse_tgju(raw, div=10):
    import json
    num = lambda v: float(str(v).replace(",", "")) / div
    rows = [[x[6], num(x[2]), num(x[1]), num(x[3])] for x in json.loads(raw)["data"]]
    df = pd.DataFrame(rows, columns=["date", "high", "low", "close"])
    df["date"] = pd.to_datetime(df.date)
    return df.set_index("date").sort_index()

def save_hist(k, df):
    run("CREATE TABLE IF NOT EXISTS hist(market TEXT,date TEXT,high REAL,low REAL,close REAL)")
    new = df.reset_index().rename(columns={"index": "date"})
    new["date"] = new.date.dt.strftime("%Y-%m-%d")
    new["market"] = k
    old = q("SELECT * FROM hist WHERE market=:m", m=k)
    both = pd.concat([old, new]).drop_duplicates("date", keep="last")
    with db().begin() as c:
        c.execute(text("DELETE FROM hist WHERE market=:m"), {"m": k})
        both.to_sql("hist", c, if_exists="append", index=False)

def read_hist(k):
    run("CREATE TABLE IF NOT EXISTS hist(market TEXT,date TEXT,high REAL,low REAL,close REAL)")
    d = q("SELECT date,high,low,close FROM hist WHERE market=:m", m=k)
    d["date"] = pd.to_datetime(d.date)
    return d.set_index("date").sort_index().tail(900)

@st.cache_data(ttl=900)
def nobitex():
    now = int(dt.datetime.now().timestamp())
    j = requests.get("https://apiv2.nobitex.ir/market/udf/history", timeout=20,
                     params={"symbol": "USDTIRT", "resolution": "D", "from": now - 900 * 86400, "to": now}).json()
    df = pd.DataFrame({"high": j["h"], "low": j["l"], "close": j["c"]},
                      index=pd.to_datetime(j["t"], unit="s").normalize()).astype(float)
    return df / 10 if df.close.iloc[-1] > 1e6 else df

@st.cache_data(ttl=900)
def ounce():
    import yfinance as yf
    df = yf.Ticker("GC=F").history(period="4y")[["High", "Low", "Close"]]
    df.columns = ["high", "low", "close"]
    df.index = df.index.tz_localize(None).normalize()
    return df

def load():
    out, errors = {}, []
    sources = {"gold": [lambda: tgju("mesghal", 10)],
               "usdt": [nobitex, lambda: tgju("crypto-tether-irr", 10)], "ons": [ounce]}
    for k, funcs in sources.items():
        for f in funcs:
            try:
                df = f()
                assert len(df) > 100
                save_hist(k, df)
                break
            except Exception:
                pass
        saved = read_hist(k)  # اگر منبع باز نشد، تاریخچه ذخیره‌شده استفاده می‌شود
        if len(saved) > 100:
            out[k] = saved
        else:
            errors.append(NAMES[k])
    return out, errors

def features(df, others):
    c, h, l = df.close, df.high, df.low
    ema = lambda n: c.ewm(span=n).mean()
    diff = c.diff()
    rsi = 100 - 100 / (1 + diff.clip(lower=0).rolling(14).mean() / (-diff.clip(upper=0)).rolling(14).mean())
    macd = ema(12) - ema(26)
    mid = lambda n: (h.rolling(n).max() + l.rolling(n).min()) / 2
    f = pd.DataFrame({
        "روند EMA": ema(20) / ema(50) - 1,
        "MACD": (macd - macd.ewm(span=9).mean()) / c,
        "RSI": rsi / 100,
        "استوکاستیک": (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()),
        "بولینگر": (c - c.rolling(20).mean()) / c.rolling(20).std(),
        "ایچیموکو": (mid(9) - mid(26)) / c,
        "حرکت ۵ روزه": c.pct_change(5)})
    for name, o in others.items():
        # انس با یک روز تأخیر: قیمت امروزش صبح ایران هنوز بسته نشده
        s = o.close.shift(1) if name == "ons" else o.close
        f["اثر " + NAMES[name]] = s.reindex(df.index, method="ffill").pct_change(3)
    return f.replace([np.inf, -np.inf], np.nan)

def forecast(df, f, h):
    """هر بار با تازه‌ترین داده دوباره آموزش می‌بیند."""
    ret = df.close.shift(-h) / df.close - 1
    ok = f.notna().all(axis=1)
    X, r = f[ok & ret.notna()], ret[ok & ret.notna()]
    y = (r > 0).astype(int)
    cut = int(len(X) * 0.8)
    fit = lambda a, b: (s := StandardScaler().fit(a), LogisticRegression(C=0.2, max_iter=1000).fit(s.transform(a), b))
    s, m = fit(X.iloc[:cut - h], y.iloc[:cut - h])
    acc = (m.predict(s.transform(X.iloc[cut:])) == y.iloc[cut:]).mean()
    s, m = fit(X, y)
    p = m.predict_proba(s.transform(f[ok].iloc[[-1]]))[0, 1]
    up = r[r > 0].tail(250).median()
    down = r[r <= 0].tail(250).median()
    effect = pd.Series(m.coef_[0] * s.transform(f[ok].iloc[[-1]])[0], index=f.columns)
    return p, acc, up, down, effect

# واژه: (اثر بر طلای ایران، تتر، انس)
WORDS = {
    "تحریم": (1, 1, 0), "حمله": (1, 1, 1), "جنگ": (1, 1, 1), "تنش": (1, 1, 0), "توافق": (-1, -1, 0),
    "آتش‌بس": (-1, -1, -1), "خروج پول از طلا": (-1, 0, 0), "عرضه ارز": (-1, -1, 0), "ریزش بورس": (1, 1, 0),
    "sanction": (1, 1, 0), "strike": (1, 1, 1), "attack": (1, 1, 1), "war": (1, 1, 1), "ceasefire": (-1, -1, -1),
    "deal": (-1, -1, 0), "rate hike": (-1, 0, -1), "rate cut": (1, 0, 1), "strong dollar": (0, 0, -1),
    "safe haven": (1, 0, 1), "gold rallies": (1, 0, 1), "gold falls": (-1, 0, -1)}
NEGATE = ["رد ", "شکست", "لغو", "reject", "collapse", "fail", "no deal"]
QUERIES = [("fa", "دلار طلا ایران"), ("fa", "مذاکرات تحریم ایران آمریکا"), ("fa", "بانک مرکزی ارز بورس تهران"),
           ("en", "Trump Iran"), ("en", "Federal Reserve gold dollar"), ("en", "war oil gold price")]

@st.cache_data(ttl=900)
def news():
    items = {}
    for lang, query in QUERIES:
        loc = "hl=fa&gl=IR&ceid=IR:fa" if lang == "fa" else "hl=en-US&gl=US&ceid=US:en"
        try:
            r = requests.get(f"https://news.google.com/rss/search?q={quote(query + ' when:1d')}&{loc}", timeout=15)
        except Exception:
            continue
        for e in feedparser.parse(r.content).entries[:20]:
            t = e.title.lower()
            words = set(t.replace(",", " ").replace(":", " ").split())
            score = np.zeros(3)
            for w, v in WORDS.items():
                if (w in words) if w in ("war", "deal", "strike") else (w in t):
                    score += v
            if any(n in t for n in NEGATE) and any(w in t for w in ("توافق", "deal", "ceasefire", "آتش‌بس")):
                score = -score
            if score.any():
                items[e.title] = (e.link, np.sign(score))
    return items

def news_weight(market):
    """وزن خبر بر اساس درستی قبلی آن تنظیم می‌شود."""
    d = graded()
    d = d[(d.market == market) & (d.news != 0)] if len(d) else d
    if len(d) < 15:
        return 0.06
    hit = ((d.news > 0) == d.up).mean()
    return float(np.clip((hit - 0.5) * 0.5, 0, 0.15))

def graded():
    p = q("SELECT * FROM preds")
    data = st.session_state.get("data", {})
    rows = []
    for _, x in p.iterrows():
        df = data.get(x.market)
        t = pd.Timestamp(x.target)
        if df is not None and t in df.index and t.date() < TODAY:
            up = df.close[t] > x.base
            rows.append({**x, "up": up, "hit": (x.prob > 0.5) == up})
    return pd.DataFrame(rows)

def analyze(data, manual):
    items = news()
    result = {}
    for i, k in enumerate(NAMES):
        if k not in data:
            continue
        df = data[k].copy()
        if manual.get(k):
            v = manual[k]
            df.loc[pd.Timestamp(TODAY)] = [v, v, v]
            save_hist(k, df.tail(1))
        f = features(df, {o: d for o, d in data.items() if o != k})
        ns = float(np.mean([s[i] for _, s in items.values() if s[i]] or [0]))
        w = news_weight(k)
        off = {"gold": {4}, "usdt": set(), "ons": {5, 6}}[k]
        day, days = max(df.index[-1].date(), TODAY - dt.timedelta(1)), []
        for h in range(1, 8):
            day += dt.timedelta(1)
            while day.weekday() in off:
                day += dt.timedelta(1)
            p, acc, up, down, effect = forecast(df, f, h)
            p = float(np.clip(p + ns * w / h, 0.05, 0.95))
            days.append(dict(date=day, p=p, acc=acc, up=up, down=down))
            if h == 1:
                main = effect
            run("DELETE FROM preds WHERE market=:m AND target=:t AND made=:d", m=k, t=str(day), d=str(TODAY))
            run("INSERT INTO preds VALUES(:d,:t,:m,:p,:b,:n)", d=str(TODAY), t=str(day), m=k, p=p, b=float(df.close.iloc[-1]), n=ns)
        # تحلیل امروز: فقط با داده تا دیروز، حتی اگر قیمت امروز وارد شده باشد
        prev = df[df.index < pd.Timestamp(TODAY)]
        if days[0]["date"] != TODAY and not (k == "ons" and TODAY.weekday() in off) and len(prev) > 100:
            pf = features(prev, {o: d[d.index < pd.Timestamp(TODAY)] for o, d in data.items() if o != k})
            p, acc, up, down, main = forecast(prev, pf, 1)
            p = float(np.clip(p + ns * w, 0.05, 0.95))
            base = float(prev.close.iloc[-1])
            days.insert(0, dict(date=TODAY, p=p, acc=acc, up=up, down=down))
            run("DELETE FROM preds WHERE market=:m AND target=:t AND made=:d", m=k, t=str(TODAY), d=str(TODAY))
            run("INSERT INTO preds VALUES(:d,:d,:m,:p,:b,:n)", d=str(TODAY), m=k, p=p, b=base, n=ns)
        if days[0]["date"] == TODAY and len(prev):
            days[0]["base"] = float(prev.close.iloc[-1])
            days[0]["sigma"] = float(prev.close.pct_change().tail(60).std())
        tr = pd.concat([df.high - df.low, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
        result[k] = dict(days=days, price=float(df.close.iloc[-1]), last=df.index[-1].date(), effect=main,
                         atr=float(tr.tail(14).mean()), sup=float(df.low.tail(20).min()), res=float(df.high.tail(20).max()))
    return result, items

def intraday(d, price):
    """برآورد آماری برای باقی‌مانده روز (ساعت ۱۱ تا ۲۴ تهران)."""
    from statistics import NormalDist
    now = dt.datetime.utcnow() + dt.timedelta(hours=3, minutes=30)
    left = float(np.clip((24 - now.hour - now.minute / 60) / 13, 0.02, 1))
    n, sig = NormalDist(), max(d["sigma"], 1e-4)
    drift = n.inv_cdf(d["p"]) * sig * left
    spread = sig * left ** 0.5
    return n.cdf((price / d["base"] - 1 + drift) / spread), n.cdf(drift / spread)

def card(title, d):
    up = d["p"] >= 0.5
    prob = d["p"] if up else 1 - d["p"]
    move = d["up"] if up else d["down"]
    power = "ضعیف" if prob < 0.57 or d["acc"] < 0.53 else "متوسط" if prob < 0.67 else "قوی"
    st.markdown(f"""<div class="card {'up' if up else 'down'}">{title}
<div class="big">{'▲ بالا' if up else '▼ پایین'} {prob:.0%}</div>
تغییر معمول در این حالت: <bdi dir="ltr">{move:+.1%}</bdi><br>
قدرت سیگنال: {power} | درستی در آزمون گذشته: {d['acc']:.0%}</div>""", unsafe_allow_html=True)

st.title("🟡 زرسنج")
tabs = st.tabs(["تحلیل", "تقویم", "دلایل و خبرها", "معاملات", "کارنامه", "راهنما"])

with tabs[0]:
    with st.expander("ورود دستی قیمت (تومان)"):
        manual = {"gold": st.number_input("مثقال", 0, step=100000), "usdt": st.number_input("تتر", 0, step=500)}
    with st.expander("ورود تاریخچه (وقتی سایت قیمت باز نمی‌شود)"):
        which = st.selectbox("بازار تاریخچه", ["gold", "usdt"], format_func=NAMES.get)
        up_file = st.file_uploader("فایل ذخیره‌شده از tgju")
        pasted = st.text_area("یا متن صفحه را اینجا بچسبانید")
        if st.button("ذخیره تاریخچه"):
            try:
                hist = parse_tgju(up_file.getvalue().decode("utf-8-sig") if up_file else pasted)
                save_hist(which, hist)
                st.success(f"{len(hist)} روز ذخیره شد.")
            except Exception:
                st.error("متن کامل نیست یا قالب آن درست نیست.")
    if st.button("شروع تحلیل", type="primary"):
        with st.spinner("در حال بررسی بازارها و خبرها..."):
            st.cache_data.clear()
            data, errors = load()
            st.session_state.data = data
            st.session_state.res, st.session_state.news = analyze(data, manual)
            st.session_state.errors = errors
    res = st.session_state.get("res", {})
    if st.session_state.get("errors"):
        st.error("داده این بخش‌ها دریافت نشد: " + "، ".join(st.session_state.errors))
    if res and not st.session_state.get("news"):
        st.warning("خبری دریافت یا امتیازدهی نشد.")
    for k, r in res.items():
        first = r["days"][0]
        is_today = first["date"] == TODAY
        card(f"{NAMES[k]}، {'امروز نسبت به دیروز (مدل پایه)' if is_today else jal(first['date'])}", first)
        if is_today and "base" in first:
            vs_prev, vs_now = intraday(first, r["price"])
            side = lambda p: f"{'▲ بالا' if p >= 0.5 else '▼ پایین'} {max(p, 1 - p):.0%}"
            st.markdown(f"""**تا پایان امروز، برآورد از همین لحظه**
- نسبت به قیمت فعلی ({r['price']:,.0f}): **{side(vs_now)}**
- نسبت به پایان روز قبل ({first['base']:,.0f}): **{side(vs_prev)}**""")
            if TODAY.weekday() == 4 and k == "gold":
                st.caption("امروز جمعه است؛ بازار رسمی تعطیل است و اطمینان این برآورد کمتر است.")
        st.caption(f"آخرین قیمت {r['price']:,.0f} (تاریخ {jal(r['last'])}) | حمایت {r['sup']:,.0f} | مقاومت {r['res']:,.0f}")
        if k == "gold":
            st.info(f"هر گرم ۱۸ عیار: {r['price'] / 4.3318:,.0f} تومان")
    m = manual["gold"] or res.get("gold", {}).get("price")
    if m and "ons" in res and "usdt" in res:
        fair = res["ons"]["price"] * res["usdt"]["price"] / 9.5742
        st.caption(f"اختلاف مظنه با ارزش محاسبه‌شده با تتر: {m / fair - 1:+.1%}")
    components.html("""<div class="tradingview-widget-container"><div class="tradingview-widget-container__widget"></div>
<script src="https://s3.tradingview.com/external-embedding/embed-widget-technical-analysis.js" async>
{"symbol":"OANDA:XAUUSD","interval":"1D","width":"100%","height":400,"locale":"fa_IR","isTransparent":true}</script></div>""", height=420)

with tabs[1]:
    if res:
        rng = st.date_input("از تاریخ تا تاریخ (میلادی)", (TODAY, TODAY + dt.timedelta(7)),
                            min_value=TODAY, max_value=TODAY + dt.timedelta(10))
        a, b = (rng[0], rng[-1]) if rng else (TODAY, TODAY)
        k = st.selectbox("بازار", list(res), format_func=NAMES.get)
        st.caption("جهت و درصد هر روز نسبت به آخرین قیمت است، نه نسبت به روز قبل.")
        for d in res[k]["days"]:
            if a <= d["date"] <= b:
                card(jal(d["date"]), d)
    else:
        st.write("اول در برگه تحلیل، دکمه «شروع تحلیل» را بزنید.")

with tabs[2]:
    for k, r in st.session_state.get("res", {}).items():
        st.subheader(NAMES[k])
        for name, v in r["effect"].sort_values(key=abs, ascending=False).head(4).items():
            st.write(f"{'🟢' if v > 0 else '🔴'} {name}")
    for title, (link, s) in list(st.session_state.get("news", {}).items())[:30]:
        marks = " | ".join(f"{n}: {'▲' if v > 0 else '▼'}" for n, v in zip(["طلا", "تتر", "انس"], s) if v)
        st.markdown(f"[{title.replace('[', '(').replace(']', ')')}]({link})  \n{marks}")

with tabs[3]:
    side = st.radio("نوع معامله", ["لانگ", "شورت"], horizontal=True)
    entry = st.number_input("قیمت ورود (مثقال، تومان)", 0, step=100000)
    qty = st.number_input("مقدار (مثقال)", 0.0, step=1.0)
    risk = st.number_input("حداکثر ضرری که تحمل می‌کنید (تومان)", 0, step=1000000)
    atr = res.get("gold", {}).get("atr")
    if atr and entry:
        dist = 1.5 * atr
        st.info(f"حد ضرر پیشنهادی: {entry - dist if side == 'لانگ' else entry + dist:,.0f}" +
                (f" | حداکثر مقدار: {risk / dist:,.2f} مثقال" if risk else ""))
    if st.button("ثبت معامله") and entry and qty:
        run("INSERT INTO trades VALUES(:i,:d,:s,:e,:q,NULL)", i=dt.datetime.utcnow().strftime("%m%d-%H%M%S"),
            d=jal(TODAY), s=side, e=entry, q=qty)
    t = q("SELECT * FROM trades")
    if len(t):
        sign = np.where(t.side == "لانگ", 1, -1)
        t["سود و زیان"] = (pd.to_numeric(t.exitp) - t.entry) * t.qty * sign
        st.dataframe(t.rename(columns={"id": "کد", "day": "تاریخ", "side": "نوع", "entry": "ورود", "qty": "مقدار", "exitp": "خروج"}), hide_index=True)
        opened = t[t.exitp.isna()].id.tolist()
        if opened:
            tid = st.selectbox("بستن معامله", opened)
            out = st.number_input("قیمت خروج", 0, step=100000)
            if st.button("بستن") and out:
                run("UPDATE trades SET exitp=:x WHERE id=:i", x=out, i=tid)
                st.rerun()
        st.download_button("دانلود پشتیبان معاملات", t.to_csv(index=False).encode("utf-8-sig"), "trades.csv")

with tabs[4]:
    g = graded()
    if len(g):
        for k, x in g.groupby("market"):
            st.metric(NAMES[k], f"{x.hit.mean():.0%}", f"{len(x)} پیش‌بینی", delta_color="off")
    else:
        st.write("هنوز پیش‌بینی سررسیدشده‌ای نیست. بعد از چند روز استفاده، نتیجه اینجا دیده می‌شود.")
    st.download_button("دانلود پشتیبان پیش‌بینی‌ها", q("SELECT * FROM preds").to_csv(index=False), "preds.csv")

with tabs[5]:
    st.markdown("""
**روش کار:** هر روز صبح «شروع تحلیل» را بزنید.

- **درصد:** احتمالی که مدل برای آن جهت می‌دهد، نه تضمین.
- **درستی در آزمون گذشته:** سهم جواب‌های درست مدل قیمت (بدون خبر) روی داده‌ای که ندیده بود. نزدیک ۵۰٪ یعنی شیر یا خط.
- **سیگنال ضعیف:** بهتر است وارد معامله نشوید.
- **دلایل:** سبز به سمت بالا و قرمز به سمت پایین اثر گذاشته است.
- **یادگیری:** مدل در هر تحلیل با داده تازه دوباره آموزش می‌بیند و وزن خبرها با کارنامه اصلاح می‌شود.
""")
    if "sqlite" in str(db().url):
        st.warning("دیتابیس آنلاین وصل نیست و داده‌ها ممکن است پاک شوند.")
