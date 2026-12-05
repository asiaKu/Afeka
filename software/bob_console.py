#!/usr/bin/env python3
"""
bob_console.py - operator console of Bob's receiver station, with a demonstration game
======================================================================================
The graphical interface named in the project charter (requirement: define a cycle,
run it, and watch the coincidence distribution and the decision; deliverable:
monitor coincidences in real time and compute the thresholds). When an attack is
suspected the key generation stops until the operator resets the alarm.

Who plays (sidebar):
  Bob   - the operator. Optional game: a hidden computer Eve attacks at random
          times; at the end "reveal" shows when she really attacked.
  Eve   - the attacker. Chooses a tool (blinding pulses as in the paper, polarized
          pulses, strong light), the pulse rate and how often to attack, and sees
          how many key bits she stole, Bob's public announcements, and why she
          was caught.
  Both  - the presenter's view: both sides on one screen.
Presenter switches: defence on/off (coincidence monitoring) and a predictable QRNG.
The attack variants other than the paper's are this project's illustrative models.

Until the development board is ready, the clicks come from the simulation or from
a recorded file.

Needs, in the same folder: bob_station.py, bb84_blinding_sim.py, analyze_tags.py
Install once:   pip install numpy scipy pandas matplotlib streamlit
Run:            streamlit run bob_console.py
"""
import io, os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bob_station as bs   # noqa: E402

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
            try:
                return orig(*a, **k)
            except TypeError:
                if "key" not in k:
                    raise
                k = dict(k)
                k.pop("key")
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


st.set_page_config(page_title="BB84 – תחנת בוב ואיב", layout="wide")
st.markdown("""<style>
.main, .block-container, [data-testid="stSidebar"] { direction: rtl; text-align: right; }
code, pre, [data-testid="stDataFrame"], [data-testid="stSlider"] { direction: ltr; }
.status { padding: 18px 22px; border-radius: 10px; font-size: 1.45rem; font-weight: 600; color: white; margin: 6px 0 14px 0; }
[data-stale="true"] { opacity: 1 !important; transition: none !important; }
.status small { display:block; font-size: 0.95rem; font-weight: 400; margin-top: 4px; }
</style>""", unsafe_allow_html=True)

# Live charts are drawn as images with matplotlib: an image is swapped whole, so the
# screen never shows an empty chart between two refreshes (vega charts in Streamlit can).
# Titles are written in Streamlit (Hebrew); the axes use short English labels.
_GREEN, _RED, _BLUE, _GREY = "#2e8b57", "#c0392b", "#5b7fa6", "#9aa5b1"


import threading
from matplotlib.ticker import FuncFormatter
# Streamlit can draw from two threads at once (the live part and a full rerun);
# matplotlib is not thread-safe, so all drawing goes through one lock that
# survives reruns (kept on the imported module).
if not hasattr(bs, "_plot_lock"):
    bs._plot_lock = threading.RLock()
def _short(v, _=None):
    """Plain tick labels (no math text): 0.1, 10, 1k, 100k, 1M."""
    for f, u in ((1e6, "M"), (1e3, "k")):
        if v >= f:
            return f"{v / f:g}{u}"
    return f"{v:g}"


_PLAIN = FuncFormatter(_short)


def _png(fig):
    for ax in fig.axes:
        if ax.get_yscale() in ("log", "symlog"):
            ax.yaxis.set_major_formatter(_PLAIN)
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def locked(fn):
    def f(*a, **k):
        with bs._plot_lock:
            return fn(*a, **k)
    return f


def _ax(figsize=(5.6, 2.5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    return fig, ax


@locked
def trend_png(df, col, thr):
    fig, ax = _ax()
    x, y = df["session"].to_numpy(), df[col].to_numpy()
    over = y >= thr
    ax.plot(x, y, color=_GREY, lw=1)
    ax.scatter(x[~over], y[~over], s=14, color=_GREEN, zorder=3)
    ax.scatter(x[over], y[over], s=18, color=_RED, zorder=3)
    ax.axhline(thr, color=_RED, ls="--", lw=1)
    ax.set_yscale("symlog", linthresh=max(1.0, thr / 2))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("session", fontsize=8); ax.set_ylabel("coincidences", fontsize=8)
    fig.tight_layout()
    return _png(fig)


@locked
def dist_png(df, col, thr):
    fig, ax = _ax()
    cap = max(int(thr * 2), 10)
    v = np.minimum(df[col].to_numpy(), cap)
    ax.hist(v, bins=np.arange(0, cap + 2) - 0.5, color=_BLUE)
    ax.axvline(thr, color=_RED, ls="--", lw=1)
    ax.set_xlim(-0.5, cap + 1)
    ax.set_xlabel(f"coincidences per session (last bar: {cap} and above)", fontsize=8)
    ax.set_ylabel("sessions", fontsize=8)
    fig.tight_layout()
    return _png(fig)


@locked
def arrival_png(stn):
    ph, cd, meta = stn.last
    tG, T = meta["tG_ps"], 1e12 / meta["fG_hz"]
    x = np.mod(ph, T) / 1e3
    h, e = np.histogram(x, bins=200, range=(0, T / 1e3))
    fig, ax = _ax()
    ax.axvspan(0, tG / 1e3, color=_GREEN, alpha=0.18, lw=0)
    ax.step(e[:-1], np.maximum(h, 0.8), where="post", color="#333", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlim(0, T / 1e3)
    ax.set_xlabel("time after gate start [ns]", fontsize=8); ax.set_ylabel("clicks", fontsize=8)
    fig.tight_layout()
    return _png(fig)


@locked
def rates_png(last):
    fig, ax = _ax()
    v = [float(last[f"cps_{n}"]) for n in "HVDA"]
    ax.bar(list("HVDA"), v, color=_BLUE)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("clicks per second", fontsize=8)
    fig.tight_layout()
    return _png(fig)


def chart(col, title, png):
    col.markdown(f"**{title}**")
    col.image(png, width="stretch")



S = st.session_state
for k, v in {"running": False, "station": None, "source": None, "cfg": None, "msg": None,
             "auto": {"left": 0, "kind": None}, "show_reveal": False}.items():
    S.setdefault(k, v)

F_REQ = 140e3          # pulse rate needed to keep the detectors blinded (model value, not measured)
STRATS = {"none": "לא תוקפת", "pulses": "סנוור עם פולסים (כמו במאמר)",
          "polarized": "סנוור עם פולסים מקוטבים", "cw": "אור חזק"}
ROLES = {"bob": "בוב – המפעיל של המקלט", "eve": "איב – התוקפת", "both": "מבט מלא (למציג)"}

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
role = sb.radio("מי משחק?", list(ROLES), format_func=ROLES.get)

with sb.expander("הגדרת מחזור (של בוב)", expanded=False):
    fG = st.number_input("קצב חלונות [MHz]", 0.001, 1000.0, 10.0, format="%g")
    tG = st.number_input("רוחב חלון גילוי [ns]", 0.5, 1000.0, 5.0, format="%g")
    sess_ms = st.number_input("אורך מושב [ms]", 1.0, 10000.0, 100.0, format="%g",
                              help="כל כמה זמן ניסוי מתקבלת הכרעה")
    pconf = st.select_slider("רמת ביטחון", [0.999, 0.9999, 0.99999, 0.999999], value=0.9999)
    qber_lim = st.number_input("סף QBER [%]", 1.0, 50.0, 11.0, format="%g") / 100
    n_cal = st.number_input("מושבי כיול", 2, 200, 10)
    tick = st.select_slider("קצב רענון [שניות]", [0.5, 1.0, 2.0, 3.0], value=1.0)
N = int(round(fG * 1e6 * sess_ms * 1e-3))

with sb.expander("הגדרות מציג", expanded=True):
    monitor = st.toggle("ההגנה פעילה (ניטור צירופים)", value=True,
                        help="כבוי = מקלט רגיל שבודק רק QBER")
    predictable = st.toggle("ה-QRNG של בוב צפוי לאיב", value=False,
                            help="המחשה: מה קורה אם איב יודעת מראש איזה בסיס נבחר")
    src_kind = st.radio("מקור נתונים", ["sim", "replay", "fpga"],
                        format_func={"sim": "סימולציה", "replay": "ניגון קובץ מוקלט",
                                     "fpga": "לוח FPGA (עוד לא מחובר)"}.get)
    preset = st.radio("ליקויי חומרה (סימולציה)", ["typical", "ideal"], horizontal=True,
                      format_func={"typical": "טיפוסיים", "ideal": "אידיאלית"}.get)
    seed = st.number_input("seed", 0, 10**6, 1)

replay_files = None
if src_kind == "replay":
    sb.caption("קבצים בפורמט של analyze_tags.py. בלי קובץ כיול, הכיול נעשה על המושבים הראשונים.")
    replay_files = tuple(sb.file_uploader(lbl, type=t) for lbl, t in [
        ("tags.csv", "csv"), ("meta.json", "json"), ("gates.csv (לא חובה)", "csv"),
        ("כיול: tags.csv (לא חובה)", "csv"), ("כיול: meta.json (לא חובה)", "json")])
    cfg = ("replay", fG, tG, N) + tuple((f.name, f.size) if f else None for f in replay_files)
elif src_kind == "sim":
    cfg = ("sim", fG, tG, N, preset, int(seed))
else:
    cfg = ("fpga",)

if S.cfg != cfg:                                   # a new cycle or source needs a new calibration
    S.cfg, S.running, S.station, S.source = cfg, False, None, None
if S.station is not None:                          # settings that need no new calibration
    S.station.monitor_coinc = monitor
    S.station.qber_limit = qber_lim
    if S.station.pconf != pconf:
        S.station.set_pconf(pconf)


def build_source():
    if src_kind == "sim":
        return bs.SimSource(fG=fG * 1e6, tG=tG * 1e-9, preset=preset, seed=int(seed)), None
    if src_kind == "replay":
        f_tags, f_meta, f_gates, f_ctags, f_cmeta = replay_files
        if not (f_tags and f_meta):
            raise ValueError("צריך להעלות tags.csv ו-meta.json")
        meta = json.load(io.BytesIO(f_meta.getvalue()))
        if meta.get("sync_channel"):
            raise ValueError("ניגון עם ערוץ sync עוד לא נתמך במסוף")
        src = bs.ReplaySource(pd.read_csv(io.BytesIO(f_tags.getvalue())), meta,
                              pd.read_csv(io.BytesIO(f_gates.getvalue())) if f_gates else None)
        cal = None
        if f_ctags and f_cmeta:
            cal = bs.ReplaySource(pd.read_csv(io.BytesIO(f_ctags.getvalue())),
                                  json.load(io.BytesIO(f_cmeta.getvalue())))
        return src, cal
    raise ValueError("הלוח עוד לא מחובר")


# ------------------------------------------------------------------ header and controls
st.title({"bob": "תחנת בוב – מסוף מפעיל", "eve": "איב – נסי לגנוב את המפתח",
          "both": "BB84 – מבט מלא על הניסוי"}[role])
st.caption({"bob": "ניטור צירופי מקרים בזמן אמת וזיהוי תקיפת סנוור גלאים",
            "eve": "המטרה: ללמוד כמה שיותר מהמפתח של בוב – בלי שבוב ישים לב",
            "both": "התוקפת והמקלט זה לצד זה"}[role])

c = st.columns(5)
if c[0].button("כיול", width="stretch", disabled=S.running or src_kind == "fpga"):
    try:
        src, cal_src = build_source()
        station = bs.BobStation(pconf=pconf, qber_limit=qber_lim, monitor_coinc=monitor)
        with st.spinner("מכייל: מושבים בלי תוקף..."):
            if src_kind == "sim":
                src.set_attack("normal")
            station.calibrate(cal_src or src, n_cal, N)
        if src_kind == "replay" and cal_src is None:
            station.event("הערה", "הכיול נעשה על המושבים הראשונים של הקובץ – בהנחה שאין בהם תוקף.")
        S.station, S.source, S.msg, S.show_reveal = station, src, None, False
    except Exception as e:
        S.msg = f"הכיול נכשל: {e}"
if c[1].button("התחל", type="primary", width="stretch", disabled=S.station is None or S.running):
    S.running = True
    S.station.event("הפעלה", "הניטור התחיל.")
if c[2].button("עצור", width="stretch", disabled=not S.running):
    S.running = False
    S.station.event("עצירה", "הניטור נעצר.")
if c[3].button("סיבוב חדש", width="stretch", disabled=S.station is None,
               help="מאפס את הנתונים ואת המונים ושומר את הכיול"):
    S.station.new_round()
    S.auto, S.show_reveal = {"left": 0, "kind": None}, False
if c[4].button("נקה הכול", width="stretch"):
    S.running, S.station, S.source = False, None, None
if S.msg:
    st.error(S.msg)

# ---- Eve's controls (her side of the game)
eve_strat, eve_rate, eve_share, auto_eve = "none", 140.0, 100, False
if role in ("eve", "both") and src_kind == "sim":
    st.subheader("הכלים של איב")
    e = st.columns([2, 1, 1])
    eve_strat = e[0].radio("מה את עושה?", list(STRATS), format_func=STRATS.get, horizontal=True)
    eve_rate = e[1].slider("קצב פולסי סנוור [kHz]", 10, 300, 140, 10,
                           disabled=eve_strat not in ("pulses", "polarized"))
    eve_share = e[2].slider("לתקוף ב-% מהמושבים", 10, 100, 100, 10, disabled=eve_strat == "none")
elif role == "bob" and src_kind == "sim":
    auto_eve = st.toggle("משחק: איב נסתרת תוקפת בזמנים אקראיים", value=False,
                         help="המחשב משחק את איב. בסוף לוחצים 'חשוף' ובודקים אם תפסת אותה.")


def choose_attack():
    """Decide who Eve is this session: the player, the hidden computer Eve, or nobody."""
    if src_kind != "sim":
        return None
    if role == "bob":
        if not auto_eve:
            return ("normal", {})
        a = S.auto
        if a["left"] <= 0 and np.random.random() < 0.08:
            a["kind"] = np.random.choice(["pulses", "polarized", "pulses", "cw"])
            a["rate"] = float(np.random.choice([60, 100, 140, 200]))
            a["left"] = int(np.random.randint(3, 9))
        if a["left"] > 0:
            a["left"] -= 1
            return kind_to_attack(a["kind"], a["rate"])
        return ("normal", {})
    if eve_strat == "none" or np.random.random() * 100 >= eve_share:
        return ("normal", {})
    return kind_to_attack(eve_strat, eve_rate)


def kind_to_attack(kind, rate_khz):
    if kind == "cw":
        return ("cw", {})
    return ("dba", {"fBPR": rate_khz * 1e3, "polarized": kind == "polarized"})


def next_session(stn):
    """Fetch and decide one session. Runs after drawing, so the screen never waits for it."""
    att = choose_attack()
    if att is not None:
        S.source.set_attack(att[0], predictable=predictable, f_req=F_REQ, **att[1])
    try:
        out = S.source.next_session(stn.N)
    except Exception as e:
        out = None
        stn.event("שגיאה", str(e))
    if out is None:
        S.running = False
        stn.event("סוף", "אין עוד נתונים במקור.")
    else:
        stn.process(*out)


# ------------------------------------------------------------------ explanations for Eve
def why_caught(row):
    r = row["reasons"]
    t = row["truth"]
    out = []
    if "מחוץ" in r:
        if "מקוטבים" in t:
            out.append("כיוונת כל פולס סנוור לגלאי אחד, אבל לא ידעת איזה בסיס ה-QRNG של בוב בחר. "
                       "בערך חצי מהפולסים נכנסו לבסיס השני, התפצלו לשני הגלאים ונספרו כצירופים מחוץ לחלון.")
        elif "סנוור" in t:
            out.append("כל פולס סנוור הגיע לשני הגלאים של הבסיס שה-QRNG בחר, ונספר כצירוף מחוץ לחלון. "
                       "בלי הפולסים הגלאים לא נשארים מסונוורים.")
        else:
            out.append("שני גלאים של אותו בסיס קלטו יחד מחוץ לחלון הגילוי.")
    if "בתוך" in r:
        if "סנוור" in t:
            out.append("קצב הפולסים נמוך מדי, והגלאים התעוררו בין פולס לפולס. מצב מזויף שנכנס לבסיס "
                       "הלא נכון התפצל והפעיל שני גלאים בתוך החלון.")
        elif "אור חזק" in t:
            out.append("האור החזק הפעיל את שני הגלאים כמעט בכל חלון.")
        else:
            out.append("שני גלאים של אותו בסיס קלטו יחד בתוך חלון הגילוי.")
    if "QBER" in r:
        out.append("ה-QBER שבוב מפרסם בערוץ הציבורי עלה מעל הסף.")
    return " ".join(out)


def why_not_caught():
    if not monitor:
        return "בוב בודק רק את ה-QBER, והסנוור לא משאיר שגיאות. זה בדיוק החור שהפרויקט סוגר."
    if predictable and eve_strat == "polarized":
        return ("ידעת מראש איזה בסיס ה-QRNG בוחר, אז כל פולס פגע בגלאי אחד בלבד ולא נוצרו צירופים. "
                "בגלל זה ה-QRNG של בוב חייב להיות אקראי וסודי.")
    return "בוב עדיין לא זיהה חריגה."


# ------------------------------------------------------------------ live part
def banner(color, head, sub):
    st.markdown(f'<div class="status" style="background:{color}">{head}<small>{sub}</small></div>',
                unsafe_allow_html=True)


def bob_banner(stn):
    if stn is None:
        banner("#8a8a8a", "לא מכויל", "יש להריץ כיול לפני תחילת הניטור.")
    elif stn.key_halted:
        last = next((e for e in reversed(stn.log) if e["סוג"] == "התרעה"), None)
        banner("#c0392b", "התרעה: חשד לתקיפה – הפקת המפתח נעצרה",
               (last["פירוט"] if last else "") + " לחזרה: 'איפוס התרעה'.")
    elif S.running:
        banner("#2e8b57", "פעיל – המפתח נאסף",
               "אין חריגה מהספים." if monitor else "ההגנה כבויה: נבדק רק QBER.")
    else:
        banner("#2f6fb3", "מוכן", "מכויל. לחצו 'התחל'.")


def eve_panel(stn, df):
    caught_row = next((r for r in reversed(stn.history) if r["alarm"]), None)
    attacking = eve_strat != "none"
    if stn.key_halted and caught_row is not None:
        banner("#c0392b", "נתפסת! בוב עצר את הפקת המפתח",
               why_caught(caught_row) + " לניסיון נוסף: בחרי כלי ולחצי 'סיבוב חדש'.")
    elif attacking:
        banner("#6c3fa0", "את תוקפת – ובוב לא שם לב", why_not_caught())
    else:
        banner("#8a8a8a", "את לא תוקפת כרגע", "בחרי כלי למעלה. בוב מודיע בערוץ הציבורי כשהוא עוצר.")
    k = st.columns(4)
    k[0].metric("ביטים שגנבת ובוב שמר", f"{stn.key_eve:,}")
    k[1].metric("החלק שלך במפתח של בוב", f"{stn.key_eve / stn.key_bits:.1%}" if stn.key_bits else "—")
    k[2].metric("ביטים שגנבת ובוב זרק", f"{stn.eve_lost():,}")
    q = stn.key_errors / stn.key_bits if stn.key_bits else None
    k[3].metric("QBER שבוב מפרסם", f"{q:.2%}" if q is not None else "—")
    st.markdown("**הערוץ הציבורי (מה שאיב רואה מבוב)**")
    pub = pd.DataFrame(stn.public[::-1] if stn.public else [{"מושב": "", "בוב מודיע": "(עדיין שקט)"}])
    st.dataframe(pub, hide_index=True, width="stretch", height=140)


def bob_panel(stn, df, last):
    bob_banner(stn)
    if st.button("איפוס התרעה – חזרה להפקת מפתח", type="primary", key="reset",
                 disabled=not stn.key_halted):
        stn.reset_alarm()
    c = st.columns(6)
    c[0].metric("מושבים", len(df))
    c[1].metric("זמן ניסוי [שניות]", f"{(len(df) * stn.N / stn.fG):.1f}")
    c[2].metric("ביטים במפתח", f"{stn.key_bits:,}")
    q = stn.key_errors / stn.key_bits if stn.key_bits else None
    c[3].metric("QBER של המפתח", f"{q:.2%}" if q is not None else "—")
    c[4].metric(f"בחלון (סף {stn.k_in})", int(last.c_in) if last is not None else "—")
    c[5].metric(f"מחוץ לחלון (סף {stn.k_out})", int(last.c_out) if last is not None else "—")
    d = st.columns([1, 1, 2])
    nd = d[0].number_input("מושבים אחרונים למחיקה", 1, 50, 3, key="nd")
    if d[1].button("מחק את המפתח שלהם", key="discard", disabled=not stn.key_bits,
                   help="אם התקיפה התחילה לפני שזוהתה, גם הביטים שלפני ההתרעה חשודים"):
        stn.discard_last(nd)
    d[2].caption(f"נמחקו עד כה {stn.discarded:,} ביטים.")
    if len(df):
        win = df.tail(300)
        l, r = st.columns(2)
        chart(l, f"צירופים מחוץ לחלון בכל מושב (קו מקווקו: סף {stn.k_out})", trend_png(win, "c_out", stn.k_out))
        chart(r, f"צירופים בתוך החלון בכל מושב (קו מקווקו: סף {stn.k_in})", trend_png(win, "c_in", stn.k_in))
        l, r = st.columns(2)
        chart(l, "התפלגות הצירופים מחוץ לחלון", dist_png(df, "c_out", stn.k_out))
        chart(r, "התפלגות הצירופים בתוך החלון", dist_png(df, "c_in", stn.k_in))
        l, r = st.columns(2)
        chart(l, "קצב קליקים בכל גלאי (מושב אחרון)", rates_png(last))
        chart(r, "זמני הגעה במושב האחרון (ירוק = חלון הגילוי)", arrival_png(stn))


@locked
def reveal_png(df):
    fig, ax = _ax((11, 2.4))
    x = df["session"].to_numpy()
    att = (df["truth"] != "אין").to_numpy()
    ax.bar(x[att], 1, width=1.0, color=_RED, alpha=0.25, label="Eve attacking")
    al = df["alarm"].to_numpy()
    ax.scatter(x[al], np.full(al.sum(), 0.5), marker="v", s=40, color=_RED, label="alarm", zorder=3)
    ax.set_yticks([]); ax.set_xlim(0.5, max(x.max(), 1) + 0.5); ax.set_xlabel("session", fontsize=8)
    ax.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    return _png(fig)


def bob_reveal(stn, df):
    if not auto_eve:
        return
    if st.button("חשוף: מתי איב באמת תקפה?", key="reveal"):
        S.show_reveal = not S.show_reveal
    if S.show_reveal and len(df):
        att = df["truth"] != "אין"
        caught = int((att & df["alarm"]).sum())
        missed = int((att & ~df["alarm"]).sum())
        false = int((~att & df["alarm"]).sum())
        st.columns(1)[0].image(reveal_png(df), width="stretch")
        st.markdown(f"**איב תקפה ב-{int(att.sum())} מושבים.** במושבים מותקפים הייתה התרעה ב-{caught}"
                    f" ולא הייתה ב-{missed}; התרעות שווא: {false}. "
                    f"איב יודעת {stn.key_eve:,} מתוך {stn.key_bits:,} הביטים שנשארו במפתח.")


def dashboard():
    stn = S.station
    if stn is None:
        bob_banner(None)
        return
    df = stn.history_df()
    last = df.iloc[-1] if len(df) else None
    if role in ("eve", "both"):
        if role == "both":
            st.subheader("הצד של איב")
        eve_panel(stn, df)
    if role in ("bob", "both"):
        if role == "both":
            st.subheader("הצד של בוב")
        bob_panel(stn, df, last)
        if role == "bob":
            bob_reveal(stn, df)
        st.subheader("יומן אירועים")
        st.dataframe(pd.DataFrame(stn.log[::-1]), hide_index=True, width="stretch", height=200, key="log")
    if S.running:
        next_session(stn)       # shown on the next refresh


import inspect, time
_frag = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
if _frag is not None and "run_every" in inspect.signature(_frag).parameters:
    _frag(dashboard, run_every=tick if S.running else None)()
else:
    # very old Streamlit: no live fragments - draw once, wait, and rerun the whole page
    dashboard()
    if S.running:
        time.sleep(tick)
        (getattr(st, "rerun", None) or st.experimental_rerun)()

if S.station is not None and S.station.history and role in ("bob", "both"):
    c = st.columns(2)
    c[0].download_button("הורד את נתוני המושבים (CSV)", S.station.history_df().to_csv(index=False).encode("utf-8-sig"),
                         file_name="bob_sessions.csv")
    c[1].download_button("הורד את יומן האירועים (CSV)", pd.DataFrame(S.station.log).to_csv(index=False).encode("utf-8-sig"),
                         file_name="bob_log.csv")
