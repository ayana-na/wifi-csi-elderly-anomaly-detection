"""Wi-Fi CSI activity dashboard: avatar, replay, alerts, results (notebook + Streamlit in one file).

Data: the saved out-of-fold predictions of the classical models (grouped 5-fold CV) and the
group-aware split file, both in the repo. Every window was predicted by a model that never saw
its recording. The locked test set is not used. Activity names are inferred, not confirmed.
"""
import os
import re
from html import escape

import numpy as np
import pandas as pd

REPO_DIR = os.environ.get("REPO_DIR", ".")
SPLIT_FILE = os.path.join(REPO_DIR, "splits", "group_aware_split", "Group with Splits.xlsx")
PRED_FILE = os.path.join(REPO_DIR, "experiments", "classical_ml", "results", "t11_cv", "t11_cv_oof_predictions.npz")

NAMES = {0: "Lie down", 1: "Fall", 2: "Walk", 3: "Pick up", 4: "Run", 5: "Sit down", 6: "Stand up"}
COLORS = {0: "#5B8DEF", 1: "#E5484D", 2: "#30A46C", 3: "#F5A524", 4: "#0EA5A4", 5: "#8E4EC6", 6: "#D6409F"}
FALL = 1
MODELS = {"SVM": "SVM", "KNN": "KNN", "HGB": "HistGradientBoosting", "RF": "Random Forest"}
FEATURES = {"both+smooth": "level + motion, smoothed", "both": "level + motion",
            "dyn+smooth": "motion only, smoothed", "level": "level only"}
CONDITIONS = {"0|0.0": "Clean signal", "0|0.15": "Noise 0.15", "0|0.3": "Noise 0.30 (stronger than training)",
              "1|0.15": "Level shift + noise 0.15"}
DEFAULT_KEY = "SVM|both+smooth|aug|0|0.0"


def name(label, inferred=True):
    return NAMES[int(label)] + (" (inferred)" if inferred else "")


def describe(key):
    """'SVM|both+smooth|aug|0|0.0' -> ('SVM - level + motion, smoothed, noise-augmented training', 'Clean signal')"""
    model, feats, train, level, noise = key.split("|")
    training = "noise-augmented training" if train == "aug" else "clean training"
    return f"{MODELS[model]} - {FEATURES[feats]}, {training}", CONDITIONS[f"{level}|{noise}"]


# ---------------------------------------------------------------- data
def load_data():
    """Split table (4,973 windows) and the saved predictions file."""
    meta = pd.read_excel(SPLIT_FILE, sheet_name="Group_with_Splits").reset_index(drop=True)
    preds = np.load(PRED_FILE, allow_pickle=False)
    keys = [k for k in preds.files if k.count("|") == 4]
    return meta, preds, keys


def predictions(preds_file, key):
    """One model/condition as a table: one row per development window."""
    df = pd.DataFrame({"pos": preds_file["pos"], "group": preds_file["g"], "fold": preds_file["fold"],
                       "y_true": preds_file["y"], "y_pred": preds_file[key]})
    assert (df["fold"] != -1).all(), "locked test windows must not be here"
    return df


# ---------------------------------------------------------------- session and alerts
def build_session(preds, meta, folds=(0,), n_recordings=20, seed=42):
    """Play several held-out recordings back to back (a demo, not a real continuous day)."""
    df = preds[preds["fold"].isin(folds)].merge(
        meta[["clip_index_in_file", "original_part"]], left_on="pos", right_index=True)
    groups = np.random.default_rng(seed).permutation(df["group"].unique())[:n_recordings]
    parts = []
    for i, g in enumerate(groups, 1):
        rec = df[df["group"] == g].sort_values(["original_part", "clip_index_in_file"])
        parts.append(rec.assign(recording=i, window_in_recording=np.arange(1, len(rec) + 1)))
    s = pd.concat(parts, ignore_index=True)
    s["step"] = np.arange(len(s))
    s["correct"] = s["y_true"] == s["y_pred"]
    return s


def fall_runs(labels, k=2):
    """(start, end) of every run of at least k fall predictions in a row."""
    runs, start = [], None
    for i, lab in enumerate(list(labels) + [None]):
        if lab == FALL and start is None:
            start = i
        elif lab != FALL and start is not None:
            if i - start >= k:
                runs.append((start, i - 1))
            start = None
    return runs


def alert_log(session, k=2):
    """One row per alert. An alert fires on the k-th fall window in a row inside one recording."""
    rows = []
    for rec, part in session.groupby("recording"):
        steps, truth = part["step"].to_numpy(), part["y_true"].to_numpy()
        for a, b in fall_runs(part["y_pred"], k):
            rows.append({"fired_at_window": int(steps[a] + k - 1), "recording": int(rec),
                         "fall_windows": int(b - a + 1),
                         "check": "labelled fall (inferred)" if (truth[a:b + 1] == FALL).any() else "false alarm"})
    return pd.DataFrame(rows, columns=["fired_at_window", "recording", "fall_windows", "check"])


def alert_now(session, step, k=2):
    row = session.iloc[step]
    seen = session[(session["recording"] == row["recording"]) & (session["step"] <= step)]["y_pred"].to_numpy()[::-1]
    run = next((i for i, v in enumerate(seen) if v != FALL), len(seen))
    return run >= k


# ---------------------------------------------------------------- metrics
def per_class(df):
    rows = []
    for c in range(7):
        tp = ((df.y_true == c) & (df.y_pred == c)).sum()
        sup, pred = (df.y_true == c).sum(), (df.y_pred == c).sum()
        r, p = (tp / sup if sup else np.nan), (tp / pred if pred else np.nan)
        rows.append({"activity": name(c), "windows": int(sup), "recall": r, "precision": p,
                     "f1": 2 * p * r / (p + r) if p + r > 0 else 0.0})
    return pd.DataFrame(rows)


def macro_f1(df):
    return float(per_class(df)["f1"].mean())


def confusion(df):
    m = np.zeros((7, 7), dtype=int)
    np.add.at(m, (df.y_true.to_numpy(), df.y_pred.to_numpy()), 1)
    return pd.DataFrame(m, index=[name(i) for i in range(7)], columns=[name(i) for i in range(7)])


def recording_alerts(df, k=2):
    """Does every fall recording raise an alert, and how many other recordings do?"""
    out = {"fall_recordings": 0, "fall_alerted": 0, "other_recordings": 0, "other_alerted": 0}
    for _, rec in df.groupby("group"):
        hit = bool(fall_runs(rec["y_pred"], k))
        kind = "fall" if (rec["y_true"] == FALL).any() else "other"
        out[f"{kind}_recordings"] += 1
        out[f"{kind}_alerted"] += hit
    return out


def summary(session, log, upto=None, k=2):
    """Caregiver summary built ONLY from logged predictions and alerts."""
    seen = session if upto is None else session[session["step"] <= upto]
    log = log if upto is None else log[log["fired_at_window"] <= upto]
    counts = ", ".join(f"{name(a)}: {n}" for a, n in seen["y_pred"].value_counts().items())
    lines = [f"{len(seen)} windows logged across {seen['recording'].nunique()} recordings.",
             f"Predicted activity by window count - {counts}.",
             "No fall alerts." if log.empty else f"{len(log)} fall alert(s), in recording(s) {', '.join(map(str, log['recording']))}.",
             "Activity names are inferred labels; this is not a medical assessment."]
    return lines


# ---------------------------------------------------------------- avatar (SVG + CSS animation)
_FIGURE = """<g class="fig"><g class="upper"><line x1="100" y1="110" x2="100" y2="66"/><circle class="head" cx="100" cy="50" r="12"/>
<g class="armL"><line x1="100" y1="72" x2="100" y2="92"/><g class="foreL"><line x1="100" y1="92" x2="100" y2="110"/></g></g>
<g class="armR"><line x1="100" y1="72" x2="100" y2="92"/><g class="foreR"><line x1="100" y1="92" x2="100" y2="110"/></g></g></g>
<g class="thighL"><line x1="100" y1="110" x2="100" y2="143"/><g class="shinL"><line x1="100" y1="143" x2="100" y2="176"/></g></g>
<g class="thighR"><line x1="100" y1="110" x2="100" y2="143"/><g class="shinR"><line x1="100" y1="143" x2="100" y2="176"/></g></g></g>"""
_CHAIR = ('<g class="chair"><line x1="78" y1="143" x2="122" y2="143"/><line x1="78" y1="143" x2="78" y2="98"/>'
          '<line x1="80" y1="143" x2="80" y2="178"/><line x1="120" y1="143" x2="120" y2="178"/></g>')
_BOX = '<rect class="box" x="140" y="166" width="14" height="12" rx="2"/>'
_BASE = """
.av{font-family:system-ui,sans-serif;text-align:center} .av svg{width:100%;max-width:330px;display:block;margin:0 auto}
.av .floor{stroke:#c9ced6;stroke-width:2} .av .fig line{stroke:var(--c);stroke-width:7;stroke-linecap:round} .av .head{fill:var(--c)}
.av .chair line{stroke:#9aa3af;stroke-width:4;stroke-linecap:round} .av .box{fill:#c9a26b}
.av .fig,.av .fig g{transform-box:view-box} .av .fig{transform-origin:100px 176px} .av .upper{transform-origin:100px 110px}
.av .armL,.av .armR{transform-origin:100px 72px} .av .foreL,.av .foreR{transform-origin:100px 92px}
.av .thighL,.av .thighR{transform-origin:100px 110px} .av .shinL,.av .shinR{transform-origin:100px 143px}
.av .thighR line,.av .armR line{opacity:.55} .av .nm{font-size:26px;font-weight:750;color:var(--c)} .av .sub{font-size:16px;color:#6b7280;margin-top:2px}
.av .ring{fill:none;stroke:#E5484D;stroke-width:4;opacity:0} .av.alert .ring{animation:ring 1s ease-out infinite}
.av .ban{display:none;background:#E5484D;color:#fff;font-size:17px;font-weight:700;border-radius:10px;padding:8px;margin:8px auto 0;max-width:330px}
.av.alert .ban{display:block;animation:blink 1s step-end infinite}
@keyframes ring{0%{opacity:.9;r:20}100%{opacity:0;r:95}} @keyframes blink{50%{opacity:.55}}
"""
_MOVES = {  # one CSS block per activity; angles positive = clockwise
    0: """.fig{transform:translate(78px,-9px) rotate(-90deg)}
.upper{animation:breathe 3s ease-in-out infinite}
@keyframes breathe{50%{transform:scale(1.03)}}""",
    1: """.fig{animation:fall 3.2s ease-in infinite}
.armL{animation:flail 3.2s infinite}
@keyframes fall{0%,20%{transform:none}30%{transform:rotate(-12deg)}55%,100%{transform:translate(78px,-9px) rotate(-90deg)}}
@keyframes flail{0%,20%{transform:rotate(-10deg)}35%{transform:rotate(-150deg)}55%,100%{transform:rotate(-40deg)}}""",
    2: """.fig{animation:cross 7s linear infinite}
.thighL,.armR{animation:swing 1s ease-in-out infinite}
.thighR,.armL{animation:swing 1s ease-in-out infinite reverse}
@keyframes swing{0%,100%{transform:rotate(-22deg)}50%{transform:rotate(22deg)}}
@keyframes cross{0%{transform:translateX(-45px)}49.9%{transform:translateX(45px)}50%{transform:translateX(45px) scaleX(-1)}100%{transform:translateX(-45px) scaleX(-1)}}""",
    3: """.upper{animation:bend 2.8s ease-in-out infinite}
.thighL,.thighR{animation:knee 2.8s ease-in-out infinite}
.shinL,.shinR{animation:shin 2.8s ease-in-out infinite}
.fig{animation:dip 2.8s ease-in-out infinite}
@keyframes bend{0%,15%,85%,100%{transform:none}45%,60%{transform:rotate(72deg)}}
@keyframes knee{0%,15%,85%,100%{transform:none}45%,60%{transform:rotate(-35deg)}}
@keyframes shin{0%,15%,85%,100%{transform:none}45%,60%{transform:rotate(60deg)}}
@keyframes dip{0%,15%,85%,100%{transform:none}45%,60%{transform:translateY(10px)}}""",
    4: """.fig{animation:cross 3s linear infinite}
.upper{transform:rotate(10deg)}
.thighL,.armR{animation:stride .5s ease-in-out infinite}
.thighR,.armL{animation:stride .5s ease-in-out infinite reverse}
.shinL{animation:kick .5s ease-in-out infinite}
.shinR{animation:kick .5s ease-in-out infinite reverse}
.foreL,.foreR{transform:rotate(-80deg)}
@keyframes stride{0%,100%{transform:rotate(-32deg)}50%{transform:rotate(28deg)}}
@keyframes kick{0%,100%{transform:rotate(8deg)}50%{transform:rotate(48deg)}}
@keyframes cross{0%{transform:translateX(-50px)}49.9%{transform:translateX(50px)}50%{transform:translateX(50px) scaleX(-1)}100%{transform:translateX(-50px) scaleX(-1)}}""",
    5: """.fig{animation:low 3s ease-in-out infinite}
.thighL,.thighR{animation:th 3s ease-in-out infinite}
.shinL,.shinR{animation:sh 3s ease-in-out infinite}
@keyframes low{0%,10%{transform:none}50%,100%{transform:translateY(33px)}}
@keyframes th{0%,10%{transform:none}50%,100%{transform:rotate(-90deg)}}
@keyframes sh{0%,10%{transform:none}50%,100%{transform:rotate(90deg)}}""",
    6: """.fig{animation:low 3s ease-in-out infinite}
.thighL,.thighR{animation:th 3s ease-in-out infinite}
.shinL,.shinR{animation:sh 3s ease-in-out infinite}
.upper{animation:lean 3s ease-in-out infinite}
@keyframes low{0%,15%{transform:translateY(33px)}60%,100%{transform:none}}
@keyframes th{0%,15%{transform:rotate(-90deg)}60%,100%{transform:none}}
@keyframes sh{0%,15%{transform:rotate(90deg)}60%,100%{transform:none}}
@keyframes lean{0%,15%{transform:none}35%{transform:rotate(25deg)}60%,100%{transform:none}}""",
}


def _scoped_css(label):
    """Prefix selectors with .av.a<label> and rename keyframes so avatars never clash on one page."""
    css = _MOVES[label]
    for kf in set(re.findall(r"@keyframes\s+([\w-]+)", css)):
        css = re.sub(rf"(?<![\w-]){kf}(?![\w-])", f"{kf}{label}", css)
    lines = []
    for line in css.splitlines():
        if line.startswith("."):
            sel, _, rest = line.partition("{")
            line = ",".join(f".av.a{label} {s}" for s in sel.split(",")) + "{" + rest
        lines.append(line)
    return "\n".join(lines)


def avatar_html(label, caption="", alert=False, banner=True):
    """HTML for one animated avatar acting out `label`."""
    label = int(label)
    props = _BOX if label == 3 else _CHAIR if label in (5, 6) else ""
    svg = (f'<svg viewBox="0 0 200 200"><line class="floor" x1="8" y1="179" x2="192" y2="179"/>{props}{_FIGURE}'
           '<circle class="ring" cx="100" cy="110" r="20"/></svg>')
    return (f"<style>{_BASE}{_scoped_css(label)}</style>"
            f'<div class="av a{label}{" alert" if alert else ""}" style="--c:{COLORS[label]}">{svg}'
            f'<div class="nm">{escape(name(label))}</div><div class="sub">{escape(caption)}</div>'
            + ('<div class="ban">FALL ALERT - check on the person</div>' if banner else "") + "</div>")


# ---------------------------------------------------------------- charts (matplotlib)
def timeline_figure(session, upto=None, k=2):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s = session if upto is None else session[session["step"] <= upto]
    fig, ax = plt.subplots(figsize=(12, 2.4))
    for y, col in ((1, "y_pred"), (0, "y_true")):
        ax.bar(s["step"], 0.8, bottom=y - 0.4, width=1.0, color=[COLORS[v] for v in s[col]], align="edge")
    for x in alert_log(s, k)["fired_at_window"]:
        ax.plot(x + 0.5, 1.55, marker="v", color="#E5484D", ms=10)
    ax.set_yticks([0, 1], ["True (inferred)", "Predicted"])
    ax.tick_params(labelsize=12)
    ax.set_xlim(0, max(len(session), 1))
    ax.set_ylim(-0.5, 1.8)
    ax.set_xlabel("window #")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(handles=[Patch(color=COLORS[i], label=name(i)) for i in range(7)], ncol=7,
              loc="upper center", bbox_to_anchor=(0.5, -0.62), frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def confusion_figure(df, title="Confusion matrix"):
    import matplotlib.pyplot as plt
    cm = confusion(df)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(cm.to_numpy(), cmap="Blues")
    for i in range(7):
        for j in range(7):
            v = cm.iat[i, j]
            ax.text(j, i, v, ha="center", va="center", fontsize=9, color="white" if v > cm.to_numpy().max() / 2 else "black")
    short = [NAMES[i] for i in range(7)]
    ax.set_xticks(range(7), short, rotation=45, ha="right")
    ax.set_yticks(range(7), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (inferred labels)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- GenAI narrator (LLM)
LLM_PROVIDERS = {
    # provider: (default model, environment variable that may hold the key)
    "Gemini": ("gemini-3.8-flash", "GEMINI_API_KEY"),
    "Claude": ("claude-haiku-5-5", "ANTHROPIC_API_KEY"),
}

LLM_RULES = """You are the narrator of a camera-free Wi-Fi activity monitor for an older person living alone.
Write a short update for a caregiver (3 to 5 sentences, plain English, calm tone).
Rules:
- Use ONLY the facts given. Do not invent times, names, causes, injuries or medical details.
- The activity names come from a model and are inferred labels; say "the system detected" or "appears to".
- If there is a fall alert, say so first and suggest checking on the person. Otherwise say no action is needed.
- Mention that this is a research prototype, not a medical device, in one short clause at the end."""


def llm_facts(session, log, step, k=2, recent=8):
    """The facts the LLM may use: only predictions and alerts logged up to `step` (no labels, no raw data)."""
    seen = session[session["step"] <= step]
    row = seen.iloc[-1]
    rec = seen[seen["recording"] == row["recording"]]
    fired = log[log["fired_at_window"] <= step]
    counts = ", ".join(f"{name(a)}: {n} windows" for a, n in seen["y_pred"].value_counts().items())
    lines = [
        f"Current window: {step} (recording {row['recording']}, window {row['window_in_recording']} of this recording).",
        f"Activity detected now: {name(row['y_pred'])}.",
        "Last windows in this recording, oldest to newest: "
        + ", ".join(name(v) for v in rec["y_pred"].tail(recent)) + ".",
        f"Alert rule: a fall alert fires after {k} fall windows in a row.",
        f"Fall alert active right now: {'YES' if alert_now(session, step, k) else 'no'}.",
        f"Fall alerts so far in this session: {len(fired)}.",
        f"Windows logged so far: {len(seen)}. Detected activity by window count - {counts}.",
    ]
    return "\n".join(lines)


def llm_prompt(facts):
    return f"{LLM_RULES}\n\nFacts:\n{facts}\n\nCaregiver update:"


def ask_llm(prompt, provider="Gemini", api_key=None, model=None, timeout=30):
    """Send the prompt to Gemini or Claude over HTTPS and return the reply text."""
    import json as _json
    import urllib.error
    import urllib.request

    default_model, env_var = LLM_PROVIDERS[provider]
    api_key = api_key or os.environ.get(env_var)
    if not api_key:
        raise RuntimeError(f"No API key: paste one in the app or set the {env_var} environment variable.")
    model = model or default_model
    if provider == "Gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        body = {"contents": [{"parts": [{"text": prompt}]}]}
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"}
        body = {"model": model, "max_tokens": 400, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url, data=_json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        detail = err.read().decode(errors="replace")[:300]
        raise RuntimeError(f"{provider} returned HTTP {err.code}: {detail}") from None
    if provider == "Gemini":
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
    return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()


def narrate(session, log, step, k=2, provider="Gemini", api_key=None, model=None):
    """LLM caregiver update; falls back to the rule-based summary when no key or the call fails."""
    try:
        return ask_llm(llm_prompt(llm_facts(session, log, step, k)), provider, api_key, model), True
    except Exception as err:  # no key, no internet, wrong model name...
        fallback = " ".join(summary(session, log, step, k))
        return f"(AI narrator unavailable: {err})\n\n{fallback}", False


# ---------------------------------------------------------------- Streamlit app
APP_CSS = """
<style>
html, body, [class*="css"], .stMarkdown, .stText { font-size: 18px; }
.block-container { padding-top: 1.6rem; max-width: 1350px; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
h1, h2, h3 { letter-spacing: -0.01em; }
.stButton > button { font-size: 18px; font-weight: 600; border-radius: 12px; padding: 0.55rem 0.9rem; }
.stTabs [data-baseweb="tab"] p { font-size: 19px; font-weight: 600; }
[data-testid="stSidebar"] { background: #f6f7fb; }
[data-testid="stSidebar"] label p { font-size: 16px; }
.hero { border-radius: 18px; padding: 18px 24px; color: #fff; margin-bottom: 14px;
        display: flex; align-items: center; gap: 16px; }
.hero .big { font-size: 30px; font-weight: 800; line-height: 1.1; }
.hero .small { font-size: 17px; opacity: .92; margin-top: 4px; }
.hero .icon { font-size: 42px; }
.ok { background: linear-gradient(120deg, #1f9d63, #2fbf7f); }
.warn { background: linear-gradient(120deg, #d98a00, #f5a524); }
.alarm { background: linear-gradient(120deg, #c62828, #e5484d); animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { filter: brightness(1.15); } }
.card { background: #fff; border: 1px solid #e7e9ef; border-radius: 16px; padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(20, 30, 60, .06); margin-bottom: 12px; }
.card .label { font-size: 15px; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }
.card .value { font-size: 28px; font-weight: 750; margin-top: 2px; }
.narrator { background: #f3f0ff; border: 1px solid #ddd3ff; border-radius: 16px; padding: 16px 20px;
            font-size: 18px; line-height: 1.5; }
.narrator .who { font-weight: 700; color: #5b3fd1; margin-bottom: 6px; }
.chips span { display: inline-block; border-radius: 999px; padding: 3px 12px; margin: 3px 4px 0 0;
              font-size: 15px; color: #fff; }
</style>
"""


def _card(label, value, color="#111827"):
    return (f'<div class="card"><div class="label">{escape(label)}</div>'
            f'<div class="value" style="color:{color}">{escape(str(value))}</div></div>')


def streamlit_app():
    import time
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="Wi-Fi CSI Activity Monitor", page_icon="📶", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    meta, preds_file, keys = st.cache_resource(load_data)()

    # ---- sidebar: two simple choices, the rest tucked away
    sb = st.sidebar
    sb.markdown("## 📶 Wi-Fi Monitor")
    sb.caption("Camera-free activity monitoring · research prototype")
    configs = sorted({k.rsplit("|", 2)[0] for k in keys}, key=lambda c: (not DEFAULT_KEY.startswith(c), c))
    config = sb.selectbox("Model", configs, format_func=lambda c: describe(c + "|0|0.0")[0])
    key = sb.selectbox("Signal quality", [k for k in keys if k.startswith(config + "|")],
                       format_func=lambda k: describe(k)[1])
    speed = sb.select_slider("Playback speed", ["Slow", "Normal", "Fast"], value="Normal")
    with sb.expander("🤖 AI narrator"):
        provider = st.selectbox("LLM", list(LLM_PROVIDERS))
        default_model, env_var = LLM_PROVIDERS[provider]
        api_key = st.text_input("API key", value=os.environ.get(env_var, ""), type="password",
                                help=f"Not saved anywhere. Or set {env_var} before starting the app.")
        llm_model = st.text_input("Model name", value=default_model)
        auto_narrate = st.checkbox("Explain automatically when a fall alert fires", value=True)
    with sb.expander("⚙️ Advanced"):
        all_folds = st.toggle("Use all 5 folds (not only validation)", value=False)
        n_rec = st.slider("Recordings in the session", 5, 60, 20)
        seed = int(st.number_input("Shuffle seed", value=42, step=1))
        k = st.slider("Fall windows in a row before an alert", 1, 5, 2)
    folds = (0, 1, 2, 3, 4) if all_folds else (0,)
    delay = {"Slow": 1.2, "Normal": 0.6, "Fast": 0.2}[speed]

    preds = predictions(preds_file, key)
    session = build_session(preds, meta, folds, n_rec, seed)
    log = alert_log(session, k)
    last = len(session) - 1
    sig = (key, folds, n_rec, seed, k)
    if st.session_state.get("sig") != sig:
        st.session_state.update(sig=sig, step=0, playing=False)
    if "next_step" in st.session_state:
        st.session_state.step = min(st.session_state.pop("next_step"), last)

    model_text, cond_text = describe(key)
    st.markdown("# Wi-Fi Activity Monitor")
    st.caption(f"{model_text} · {cond_text} · replaying {n_rec} held-out recordings · activity names are inferred")
    live, timeline, results, about = st.tabs(["🧍  Live", "📈  Timeline", "📊  Results", "ℹ️  About"])

    with live:
        b1, b2, b3, sl = st.columns([1.1, 1, 1.2, 4.5])
        if b1.button("⏸  Pause" if st.session_state.playing else "▶  Play", use_container_width=True, type="primary"):
            st.session_state.playing = not st.session_state.playing
        if b2.button("⏮  Restart", use_container_width=True):
            st.session_state.update(step=0, playing=False)
        if b3.button("⏭  Next fall", use_container_width=True):
            later = log[log["fired_at_window"] > st.session_state.step]
            if not later.empty:
                st.session_state.step = int(later["fired_at_window"].iloc[0])
            st.session_state.playing = False
        step = sl.slider("Window", 0, last, key="step", label_visibility="collapsed")

        row = session.iloc[step]
        alarm = alert_now(session, step, k)
        if alarm:
            hero = ("alarm", "🚨", "FALL ALERT", "Check on the person now.")
        elif row.y_pred == FALL:
            hero = ("warn", "⚠️", "Possible fall", "Waiting for the next window to confirm.")
        else:
            hero = ("ok", "✅", "All normal", f"Detected: {name(row.y_pred)}")
        st.markdown(f'<div class="hero {hero[0]}"><div class="icon">{hero[1]}</div><div>'
                    f'<div class="big">{hero[2]}</div><div class="small">{escape(hero[3])}</div></div></div>',
                    unsafe_allow_html=True)

        left, right = st.columns([1, 1.15], gap="large")
        with left:
            caption = "✓ matches the dataset label" if row.correct else f"✗ dataset label: {name(row.y_true)}"
            components.html(avatar_html(row.y_pred, caption, alarm, banner=False), height=400)
        with right:
            c1, c2 = st.columns(2)
            c1.markdown(_card("Detected activity", name(row.y_pred, False), COLORS[int(row.y_pred)]),
                        unsafe_allow_html=True)
            c2.markdown(_card("Recording", f"{row.recording} of {n_rec}"), unsafe_allow_html=True)
            recent = session[(session["recording"] == row.recording) & (session["step"] <= step)]["y_pred"].tail(8)
            chips = "".join(f'<span style="background:{COLORS[int(v)]}">{NAMES[int(v)]}</span>' for v in recent)
            st.markdown(f'<div class="card"><div class="label">Last windows in this recording</div>'
                        f'<div class="chips">{chips}</div></div>', unsafe_allow_html=True)

            cache = st.session_state.setdefault("narrations", {})
            ask = st.button("🤖  Explain what is happening", use_container_width=True)
            if auto_narrate and step in set(log["fired_at_window"]) and (sig, provider, step) not in cache:
                ask = True
            if ask:
                with st.spinner("Asking the AI narrator..."):
                    cache[(sig, provider, step)] = narrate(session, log, step, k, provider, api_key or None, llm_model)
            if (sig, provider, step) in cache:
                text, ok = cache[(sig, provider, step)]
                who = f"AI narrator ({provider})" if ok else "Summary (AI narrator not connected)"
            else:
                text, who = " ".join(summary(session, log, step, k)), "Summary so far"
            st.markdown(f'<div class="narrator"><div class="who">{escape(who)}</div>'
                        f'{escape(text).replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

        st.pyplot(timeline_figure(session, step, k), clear_figure=True)
        if st.session_state.playing:
            if step < last:
                time.sleep(delay)
                st.session_state.next_step = step + 1
                st.rerun()
            st.session_state.playing = False

    with timeline:
        st.markdown("### The whole session")
        st.pyplot(timeline_figure(session, None, k), clear_figure=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown(_card("Windows correct", f"{session.correct.mean():.0%}"), unsafe_allow_html=True)
        m2.markdown(_card("Fall alerts", len(log), COLORS[FALL] if len(log) else "#111827"), unsafe_allow_html=True)
        m3.markdown(_card("Recordings", n_rec), unsafe_allow_html=True)
        t1, t2 = st.columns(2)
        t1.markdown("**Time per detected activity**")
        t1.bar_chart(session["y_pred"].map(lambda v: NAMES[int(v)]).value_counts().rename("windows"))
        t2.markdown("**Alert log**")
        if log.empty:
            t2.write("No fall alerts in this session.")
        else:
            t2.dataframe(log, hide_index=True, use_container_width=True)

    with results:
        scope = preds[preds["fold"].isin(folds)]
        table = per_class(scope)
        ra = recording_alerts(scope, k)
        r1, r2, r3, r4 = st.columns(4)
        r1.markdown(_card("Macro-F1", f"{macro_f1(scope):.3f}"), unsafe_allow_html=True)
        r2.markdown(_card("Accuracy", f"{(scope.y_true == scope.y_pred).mean():.1%}"), unsafe_allow_html=True)
        r3.markdown(_card("Falls caught", f"{table.loc[FALL, 'recall']:.0%}", COLORS[FALL]), unsafe_allow_html=True)
        r4.markdown(_card("Fall recordings alerted", f"{ra['fall_alerted']} / {ra['fall_recordings']}"),
                    unsafe_allow_html=True)
        st.markdown(f"False alerts: **{ra['other_alerted']} of {ra['other_recordings']}** recordings without a fall.")
        x1, x2 = st.columns([1.1, 1], gap="large")
        x1.pyplot(confusion_figure(scope), clear_figure=True)
        x2.dataframe(table.round(3), hide_index=True, use_container_width=True, height=300)
        with st.expander("Compare all models under this signal quality"):
            cond = key.split("|", 3)[3]
            rows = []
            for kk in keys:
                if kk.split("|", 3)[3] == cond:
                    p = predictions(preds_file, kk)
                    p = p[p["fold"].isin(folds)]
                    rows.append({"model": describe(kk)[0], "macro_f1": round(macro_f1(p), 3),
                                 "fall_recall": round(per_class(p).loc[FALL, "recall"], 3)})
            st.dataframe(pd.DataFrame(rows).sort_values("macro_f1", ascending=False), hide_index=True,
                         use_container_width=True)

    with about:
        st.markdown(ABOUT)


ABOUT = """
**What it shows.** Held-out recordings replayed window by window. The avatar acts out the *predicted*
activity; a fall alert fires after the chosen number of fall predictions in a row.

**Where predictions come from.** Saved out-of-fold predictions from grouped 5-fold cross-validation on
the 452 development recordings: no window was predicted by a model that had seen its recording.
The locked test set (104 recordings) is not used.

**AI narrator.** An LLM (Gemini or Claude, with your own API key) turns the logged predictions and
alerts into a short caregiver update. It only receives those facts, never the raw signal or the labels,
and is told not to invent anything. Without a key the rule-based summary is shown instead.

**Why alerts come from the classifier.** The autoencoder anomaly detector scored ROC-AUC 0.197
(below chance), so it is not used for alerts.

**Limitations.** Activity names are inferred, not confirmed by SenseFi. A session stitches separate
recordings together. Windows inside a recording are shown in file order (their true time order needs
the raw data). One room and one device. Research prototype, not a medical device.
"""


def _in_streamlit():
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


if _in_streamlit():
    streamlit_app()