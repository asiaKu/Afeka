#!/usr/bin/env python3
"""
gui_app.py - user interface for the BB84 blinding-attack simulation and analysis
================================================================================
A window in the browser over the two real scripts (bb84_blinding_sim.py and
analyze_tags.py, which must sit in the same folder). Nothing here is a copy of
the physics: every button calls those scripts.

Install once:   pip install numpy scipy pandas matplotlib streamlit
Run:            streamlit run gui_app.py
The browser opens at http://localhost:8501. Every run is saved under gui_runs/.

Tabs
----
1. Statistical simulation - many sessions, thresholds, detection rates (figures 1-2).
2. Time tags              - write tag files for normal / strong light / blinding,
                            then analyse them like lab data (arrival histogram).
3. Lab data               - upload tags.csv + meta.json (+ gates, + a calibration run)
                            and get the verdict.
"""
import io, json, os, shutil, sys, time, zipfile, contextlib
from datetime import datetime

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bb84_blinding_sim as sim      # noqa: E402
import analyze_tags as an            # noqa: E402

RUNS = os.path.join(HERE, "gui_runs")
SCEN_HE = {"normal": "תקין", "cw": "אור חזק", "dba": "סנוור + מצבים מזויפים"}

# ---- compatibility with older Streamlit versions (before width="stretch" and st.fragment)
def _install_compat():
    from streamlit.delta_generator import DeltaGenerator

    def wrap(orig):
        def f(*a, **k):
            if k.get("width") == "stretch":
                try:
                    return orig(*a, **k)
                except Exception:
                    k = dict(k)
                    k.pop("width")
                    k["use_container_width"] = True
            return orig(*a, **k)
        f._compat = True
        return f

    for name in ("button", "dataframe", "altair_chart", "download_button", "image"):
        orig = getattr(DeltaGenerator, name, None)
        if orig is not None and not getattr(orig, "_compat", False):
            setattr(DeltaGenerator, name, wrap(orig))
        mod = getattr(st, name, None)
        if mod is not None and not getattr(mod, "_compat", False):
            setattr(st, name, wrap(mod))


_install_compat()


st.set_page_config(page_title="BB84 – הגנה מפני סנוור גלאים", layout="wide")
st.markdown("""<style>
.main, .block-container, [data-testid="stSidebar"] { direction: rtl; text-align: right; }
code, pre, .stCode, [data-testid="stTable"], [data-testid="stDataFrame"] { direction: ltr; text-align: left; }
</style>""", unsafe_allow_html=True)


def new_dir(tag):
    d = os.path.join(RUNS, datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + tag)
    os.makedirs(d, exist_ok=True)
    return d


def zip_bytes(folder):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, folder))
    return buf.getvalue()


def run_quiet(fn, *args, **kw):
    """Run a script function and keep what it prints, to show under the results."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        res = fn(*args, **kw)
    return res, out.getvalue()


DECIDED_HE = {"poisson (calibration run)": "סף מכויל (ריצת כיול)", "paper thresholds": "סף המאמר"}


def verdict_box(res):
    by = DECIDED_HE.get(res["decided_by"], res["decided_by"])
    if res["verdict"] == "no alarm":
        st.success(f"אין התרעה  ·  הוחלט לפי: {by}")
    else:
        st.error(f"חשד לתקיפה  ·  הוחלט לפי: {by}")


# ---------------------------------------------------------------- sidebar: parameters
sb = st.sidebar
sb.header("פרמטרים")
preset = sb.radio("ליקויי חומרה", ["ideal", "typical"], horizontal=True,
                  format_func=lambda p: "חומרה אידיאלית" if p == "ideal" else "ערכים טיפוסיים")
base = sim.TYPICAL if preset == "typical" else sim.IDEAL

with sb.expander("מערכת", expanded=True):
    fG = st.number_input("קצב חלונות fG [MHz]", 0.0001, 1000.0, 10.0, format="%g")
    tG = st.number_input("רוחב חלון tG [ns]", 0.1, 1000.0, 5.0, format="%g")
    tout = st.number_input("חלון ספירה מחוץ לחלון [µs] (0 = כל הרווח)", 0.0, 1e6, 0.0, format="%g")
    n_mean = st.number_input("פוטונים לפולס ⟨n⟩", 0.001, 10.0, 0.1, format="%g")
    eB = st.number_input("יעילות גילוי εB", 0.001, 1.0, 0.25, format="%g")
    eQCh = st.number_input("העברת הערוץ εQCh", 0.001, 1.0, 0.16, format="%g")
    fDCR = st.number_input("ספירות חושך לגלאי [cps]", 0.0, 1e6, 1000.0, format="%g")
    e_opt = st.number_input("שגיאת יישור", 0.0, 0.5, 0.01, format="%g")

with sb.expander("ליקויי חומרה", expanded=preset == "typical"):
    p_xt = st.number_input("crosstalk", 0.0, 1.0, float(base["p_xt"]), format="%g", key=f"xt{preset}")
    ext_db = st.number_input("יחס הכחדה של המתג [dB] (0 = מושלם)", 0.0, 100.0,
                             float(base["ext_db"] or 0.0), format="%g", key=f"ext{preset}")
    p_ap = st.number_input("afterpulsing", 0.0, 1.0, float(base["p_ap"]), format="%g", key=f"ap{preset}")
    tau_d = st.number_input("זמן מת [ns]", 0.0, 1e5, float(base["tau_d"]) * 1e9, format="%g", key=f"td{preset}")
    jitter = st.number_input("jitter [ps rms]", 0.0, 1e5, float(base["jitter"]) * 1e12, format="%g", key=f"jt{preset}")

with sb.expander("התוקפת"):
    m = st.number_input("אור חזק: פוטונים לחלון m", 0.0, 1e4, 20.0, format="%g")
    fBPR = st.number_input("סנוור: קצב פולסי סנוור [kHz]", 0.0, 1e5, 140.0, format="%g")

with sb.expander("הכרעה"):
    pconf = st.select_slider("רמת ביטחון", [0.99, 0.999, 0.9999, 0.99999, 0.999999], value=0.9999)
    sigma_dcr = st.number_input("אי-ודאות בספירות חושך (לסף המאמר) [cps]", 0.0, 1e6, 100.0, format="%g")
    sigma_q = st.number_input("אי-ודאות בקצב הכולל (לסף המאמר) [cps]", 0.0, 1e9, 1000.0, format="%g")
    seed = st.number_input("seed", 0, 10**9, 1, step=1)


def common_argv():
    a = ["--preset", preset,
         "--fG", f"{fG * 1e6:g}", "--tG", f"{tG * 1e-9:g}",
         "--n-mean", f"{n_mean:g}", "--eB", f"{eB:g}", "--eQCh", f"{eQCh:g}",
         "--fDCR", f"{fDCR:g}", "--e-opt", f"{e_opt:g}",
         "--p-xt", f"{p_xt:g}", "--ext-db", f"{ext_db:g}", "--p-ap", f"{p_ap:g}",
         "--tau-d", f"{tau_d * 1e-9:g}", "--jitter", f"{jitter * 1e-12:g}",
         "--m", f"{m:g}", "--fBPR", f"{fBPR * 1e3:g}",
         "--pconf", f"{pconf:g}", "--sigma-dcr", f"{sigma_dcr:g}", "--sigma-qintot", f"{sigma_q:g}",
         "--seed", str(int(seed))]
    if tout > 0:
        a += ["--t-out", f"{tout * 1e-6:g}"]
    return a


st.title("BB84 – הגנה מפני סנוור גלאים")
st.caption("ממשק מעל bb84_blinding_sim.py ו-analyze_tags.py. הפרמטרים בסרגל הצד משמשים את שתי הלשוניות הראשונות.")
tab1, tab2, tab3 = st.tabs(["סימולציה סטטיסטית", "חותמות זמן", "נתוני מעבדה"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.write("מריץ הרבה מושבים בכל תרחיש, מחשב ספים ובודק כמה התרעות שווא וכמה זיהויים יש.")
    c = st.columns(4)
    gates = c[0].number_input("חלונות למושב", 10_000, 100_000_000, 1_000_000, step=100_000)
    cal = c[1].number_input("חלונות בכיול", 100_000, 500_000_000, 5_000_000, step=1_000_000)
    ns = c[2].number_input("מושבים תקינים", 1, 1000, 30)
    na = c[3].number_input("מושבים לכל תקיפה", 1, 1000, 10)
    c = st.columns(2)
    sweep = c[0].number_input("מושבים לכל עוצמה בסריקת m (0 = בלי)", 0, 100, 5)
    sens = c[1].checkbox("ניתוח רגישות (כל ליקוי בנפרד; לוקח יותר זמן)")
    total = cal + gates * (ns + 2 * na + 13 * sweep)
    st.caption(f"בערך {total / 1e6:,.0f} מיליון חלונות בסך הכול.")
    if st.button("הרץ סימולציה", type="primary", key="run1"):
        out = new_dir("stats")
        argv = common_argv() + ["--gates", str(int(gates)), "--cal-gates", str(int(cal)),
                                "--normal-sessions", str(int(ns)), "--attack-sessions", str(int(na)),
                                "--sweep-sessions", str(int(sweep)), "--outdir", out]
        if sens:
            argv.append("--sensitivity")
        t0 = time.time()
        with st.spinner("מריץ..."):
            _, log = run_quiet(sim.main, argv)
        st.session_state["stats"] = dict(out=out, log=log, secs=time.time() - t0, sens=sens)
    r = st.session_state.get("stats")
    if r:
        st.success(f"הסתיים ב-{r['secs']:.0f} שניות. נשמר ב-{os.path.relpath(r['out'], HERE)}")
        if r["sens"]:
            p = os.path.join(r["out"], "sensitivity.csv")
            st.dataframe(pd.read_csv(p), width="stretch", hide_index=True)
            st.image(os.path.join(r["out"], "fig3_sensitivity.png"))
        else:
            summ = pd.read_csv(os.path.join(r["out"], "summary.csv"))
            summ["scenario"] = summ["scenario"].map(SCEN_HE).fillna(summ["scenario"])
            st.subheader("סיכום")
            st.dataframe(summ.style.format(precision=3), width="stretch", hide_index=True)
            for f, cap in [("fig1_coincidences.png", "גרף 1 – צירופים בכל מושב מול הספים"),
                           ("fig2_detection_vs_m.png", "גרף 2 – זיהוי לפי עוצמת האור")]:
                p = os.path.join(r["out"], f)
                if os.path.exists(p):
                    st.image(p, caption=cap)
        with st.expander("פלט ההרצה"):
            st.code(r["log"] or "(ריק)")
        st.download_button("הורד את כל התוצאות (zip)", zip_bytes(r["out"]),
                           file_name=os.path.basename(r["out"]) + ".zip")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.write("כותב קבצי חותמות זמן כמו שמכשיר התיוג במעבדה מוציא, ואז מנתח אותם בלי לדעת מה קרה בפועל.")
    c = st.columns(3)
    scen = c[0].multiselect("תרחישים", ["normal", "cw", "dba"], ["normal", "cw", "dba"],
                            format_func=SCEN_HE.get)
    tgates = c[1].number_input("חלונות בכל קובץ", 10_000, 20_000_000, 1_000_000, step=100_000)
    cgates = c[2].number_input("חלונות בריצת הכיול (0 = בלי, לפי סף המאמר)", 0, 50_000_000,
                               10_000_000, step=1_000_000)
    c = st.columns(3)
    delay = c[0].number_input("השהיה קבועה [ns] (התוכנית צריכה למצוא אותה)", 0.0, 1e6, 12.3, format="%g")
    ap_delay = c[1].number_input("השהיית afterpulse ממוצעת [ns]", 0.0, 1e6, 20.0, format="%g")
    sync = c[2].checkbox("להוסיף ערוץ sync (5)")
    if st.button("צור קבצים ונתח", type="primary", key="run2", disabled=not scen):
        out = new_dir("tags")
        extra = ["--delay", f"{delay * 1e-9:g}", "--ap-delay", f"{ap_delay * 1e-9:g}"] + (["--tag-sync"] if sync else [])
        t0 = time.time()
        with st.spinner("כותב קבצים ומנתח..."):
            log = ""
            calib = None
            if cgates > 0:
                cdir = os.path.join(out, "calib")
                _, l = run_quiet(sim.main, common_argv() + extra + [
                    "--tags", "normal", "--tag-gates", str(int(cgates)), "--outdir", cdir,
                    "--seed", str(int(seed) + 1000)])
                log += "כיול: " + l
                calib = os.path.join(cdir, "tags_normal")
            _, l = run_quiet(sim.main, common_argv() + extra + [
                "--tags", ",".join(scen), "--tag-gates", str(int(tgates)), "--outdir", out])
            log += l
            results = {}
            for s in scen:
                res, l = run_quiet(an.analyze, os.path.join(out, f"tags_{s}"), calib=calib, pconf=pconf)
                results[s] = res
        st.session_state["tags"] = dict(out=out, res=results, log=log, secs=time.time() - t0,
                                        true_delay=delay)
    r = st.session_state.get("tags")
    if r:
        st.success(f"הסתיים ב-{r['secs']:.0f} שניות. נשמר ב-{os.path.relpath(r['out'], HERE)}")
        rows = []
        for s, res in r["res"].items():
            rows.append({"תרחיש": SCEN_HE[s], "הכרעה": "חשד לתקיפה" if res["verdict"] != "no alarm" else "אין התרעה",
                         "צירופים בחלון": res["c_in"], "צירופים מחוץ לחלון": res["c_out"],
                         "QBER": res.get("qber"), "תחילת חלון שנמצאה [ns]": res["gate_offset_ps"] / 1e3,
                         "סף מכויל בחלון": res.get("thr_poisson_in_count"),
                         "סף מכויל מחוץ": res.get("thr_poisson_out_count")})
        st.dataframe(pd.DataFrame(rows).style.format(precision=4), width="stretch", hide_index=True)
        st.caption(f"ההשהיה שהוכנסה בסימולציה: {r['true_delay']:g} ns")
        for s, res in r["res"].items():
            st.subheader(SCEN_HE[s])
            verdict_box(res)
            st.image(os.path.join(r["out"], f"tags_{s}", "arrival_histogram.png"))
            with st.expander("כל התוצאות (result.json)"):
                st.json(res)
        with st.expander("פלט ההרצה"):
            st.code(r["log"] or "(ריק)")
        st.download_button("הורד את הקבצים (zip)", zip_bytes(r["out"]),
                           file_name=os.path.basename(r["out"]) + ".zip")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.write("ניתוח של מדידה אמיתית. מעלים את הקבצים בפורמט של analyze_tags.py. "
             "הפרמטרים בסרגל הצד לא משמשים כאן: הכול נלקח מ-meta.json.")
    meta_tpl = {
        "format": "bb84-tags v1", "time_unit": "ps", "scenario": "lab", "gates": 1000000,
        "fG_hz": 10e6, "tG_ps": 5000, "t_out_ps": 95000,
        "channels": {"1": "H", "2": "V", "3": "D", "4": "A"}, "pairs": {"0": [1, 2], "1": [3, 4]},
        "sync_channel": None, "gate0_start_ps": None,
        "system": {"n_mean": 0.1, "eB": 0.25, "fDCR_cps": 1000, "sigma_dcr_cps": 100, "sigma_qintot_cps": 1000}}
    st.download_button("הורד תבנית meta.json למילוי", json.dumps(meta_tpl, indent=2, ensure_ascii=False),
                       file_name="meta.json")
    c = st.columns(3)
    f_tags = c[0].file_uploader("tags.csv (time_ps, channel)", type="csv", key="u_tags")
    f_meta = c[1].file_uploader("meta.json", type="json", key="u_meta")
    f_gates = c[2].file_uploader("gates.csv (לא חובה, ל-QBER)", type="csv", key="u_gates")
    st.markdown("**ריצת כיול (לא חובה):** מדידה של המערכת בלי תוקף. בלעדיה ההכרעה לפי סף המאמר.")
    c = st.columns(2)
    f_ctags = c[0].file_uploader("tags.csv של הכיול", type="csv", key="u_ctags")
    f_cmeta = c[1].file_uploader("meta.json של הכיול", type="json", key="u_cmeta")
    off = st.number_input("תחילת החלון אחרי השעון [ps] (0 = למצוא מהנתונים)", 0.0, 1e12, 0.0, format="%g")
    ready = f_tags is not None and f_meta is not None
    if st.button("נתח", type="primary", key="run3", disabled=not ready):
        out = new_dir("lab")
        run_dir = os.path.join(out, "run")
        os.makedirs(run_dir)
        for f, n in [(f_tags, "tags.csv"), (f_meta, "meta.json"), (f_gates, "gates.csv")]:
            if f is not None:
                open(os.path.join(run_dir, n), "wb").write(f.getvalue())
        calib = None
        if f_ctags is not None and f_cmeta is not None:
            calib = os.path.join(out, "calib")
            os.makedirs(calib)
            open(os.path.join(calib, "tags.csv"), "wb").write(f_ctags.getvalue())
            open(os.path.join(calib, "meta.json"), "wb").write(f_cmeta.getvalue())
        try:
            with st.spinner("מנתח..."):
                res, log = run_quiet(an.analyze, run_dir, calib=calib, pconf=pconf,
                                     offset_ps=off if off > 0 else None)
            st.session_state["lab"] = dict(out=out, res=res, log=log, err=None)
        except Exception as e:      # show the problem instead of a stack trace page
            st.session_state["lab"] = dict(out=out, res=None, log="", err=f"{type(e).__name__}: {e}")
    r = st.session_state.get("lab")
    if r:
        if r["err"]:
            st.error("הניתוח נכשל. בדקו שהקבצים בפורמט הנכון ושב-meta.json יש את כל השדות.\n\n" + r["err"])
        else:
            res = r["res"]
            verdict_box(res)
            c = st.columns(4)
            c[0].metric("צירופים בחלון", res["c_in"])
            c[1].metric("צירופים מחוץ לחלון", res["c_out"])
            c[2].metric("QBER", f"{res['qber']:.2%}" if res.get("qber") is not None else "—")
            c[3].metric("תחילת חלון [ns]", f"{res['gate_offset_ps'] / 1e3:.2f}")
            st.image(os.path.join(r["out"], "run", "arrival_histogram.png"))
            with st.expander("כל התוצאות (result.json)"):
                st.json(res)
            st.download_button("הורד תוצאות (zip)", zip_bytes(r["out"]),
                               file_name=os.path.basename(r["out"]) + ".zip")
