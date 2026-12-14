"""CheXpertAI - Streamlit dashboard. Run from the project folder:  streamlit run app.py"""
import html
import io

import streamlit as st
from PIL import Image

import chatbot
from config import CHECKPOINT_PATH, LABEL_INFO
from model import check_input, finding_levels, get_device, gradcam_map, load_checkpoint, overlay_cam, predict

st.set_page_config(page_title="CheXpertAI", page_icon="🫁", layout="wide", initial_sidebar_state="expanded")

PAGES = ["X-ray Analysis", "Prediction Results", "Grad-CAM", "AI Chatbot"]
ICONS = {"X-ray Analysis": "🩻", "Prediction Results": "📊", "Grad-CAM": "🔥", "AI Chatbot": "💬"}
SUGGESTIONS = ["What does my result mean?", "Which diseases can the system detect?", "When should I see a doctor?"]

CSS = """
<style>
:root{--bg:#0a1020;--panel:#101a30;--panel2:#0d1527;--line:#1d2b4a;--text:#e6eefc;--muted:#8ea3c7;--cyan:#22d3ee;--blue:#3b82f6;--ok:#34d399;--warn:#fbbf24;}
.stApp{background:radial-gradient(1200px 600px at 85% -10%,#12234a 0%,var(--bg) 55%);color:var(--text);}
#MainMenu,footer,[data-testid="stToolbar"]{visibility:hidden;display:none;} header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2rem;padding-bottom:3rem;max-width:1280px;}
h1,h2,h3,h4{color:var(--text);letter-spacing:-.01em;}
[data-testid="stSidebar"]{background:var(--panel2);border-right:1px solid var(--line);}
[data-testid="stSidebar"] .block-container{padding-top:1.4rem;}
.brand{display:flex;align-items:center;gap:.7rem;margin-bottom:1.4rem;}
.brand .logo{width:42px;height:42px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:22px;
 background:linear-gradient(135deg,var(--blue),var(--cyan));box-shadow:0 6px 22px rgba(34,211,238,.25);}
.brand .name{font-weight:700;font-size:1.15rem;line-height:1.1;} .brand .tag{color:var(--muted);font-size:.74rem;}
[data-testid="stSidebar"] div[role="radiogroup"]{gap:.25rem;}
[data-testid="stSidebar"] div[role="radiogroup"] label{padding:.62rem .8rem;border-radius:10px;border:1px solid transparent;cursor:pointer;width:100%;transition:.15s;}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:#13203c;}
[data-testid="stSidebar"] div[role="radiogroup"] label > div > div:first-child{display:none;}
[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"],[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(90deg,rgba(59,130,246,.28),rgba(34,211,238,.10));border-color:#25508f;}
[data-testid="stSidebar"] div[role="radiogroup"] label p{font-weight:600;font-size:.95rem;}
.card{background:linear-gradient(180deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:16px;padding:1.05rem 1.2rem;box-shadow:0 8px 28px rgba(0,0,0,.28);}
.stat .k{color:var(--muted);font-size:.74rem;text-transform:uppercase;letter-spacing:.09em;}
.stat .v{font-size:1.28rem;font-weight:700;margin-top:.25rem;} .stat .s{color:var(--muted);font-size:.8rem;margin-top:.1rem;}
.accent{color:var(--cyan);}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]){border-radius:16px;}
div[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(180deg,var(--panel),var(--panel2));border-color:var(--line)!important;border-radius:16px;}
.page-title{font-size:2rem;font-weight:750;margin:0;letter-spacing:-.02em;} .page-sub{color:var(--muted);margin:.2rem 0 1.5rem;font-size:1rem;}
.sec{font-weight:650;font-size:1.02rem;margin-bottom:.6rem;} .sec small{color:var(--muted);font-weight:400;margin-left:.4rem;}
.row{display:flex;align-items:center;justify-content:space-between;margin-top:.85rem;}
.row .n{font-weight:560;} .row .p{font-weight:700;font-variant-numeric:tabular-nums;}
.bar{height:9px;border-radius:99px;background:#16233f;overflow:hidden;margin-top:.35rem;}
.bar > div{height:100%;border-radius:99px;background:linear-gradient(90deg,#2f63c9,#3b82f6);}
.bar.maybe > div{background:linear-gradient(90deg,#b7791f,var(--warn));}
.bar.hit > div{background:linear-gradient(90deg,var(--blue),var(--cyan));box-shadow:0 0 12px rgba(34,211,238,.55);}
.badge{font-size:.68rem;padding:.12rem .5rem;border-radius:99px;margin-left:.5rem;background:rgba(34,211,238,.13);color:var(--cyan);border:1px solid rgba(34,211,238,.35);}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.45rem;}
.chip{display:inline-block;padding:.22rem .7rem;margin:.15rem .3rem .15rem 0;border-radius:99px;font-size:.82rem;font-weight:600;background:rgba(34,211,238,.13);color:var(--cyan);border:1px solid rgba(34,211,238,.35);}
.chip.maybe{background:rgba(251,191,36,.12);color:var(--warn);border-color:rgba(251,191,36,.4);}
.badge.maybe{background:rgba(251,191,36,.12);color:var(--warn);border-color:rgba(251,191,36,.4);}
.chip.none{background:rgba(52,211,153,.12);color:var(--ok);border-color:rgba(52,211,153,.35);}
.step{display:inline-block;font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--cyan);margin-bottom:.35rem;}
.help{display:flex;gap:.6rem;margin:.55rem 0;} .help b{min-width:11.5rem;display:inline-block;}
.legend{height:10px;border-radius:99px;background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000);margin-top:.5rem;}
.note{color:var(--muted);font-size:.8rem;line-height:1.45;}
[data-testid="stFileUploader"] section{background:#0c1426;border:1.5px dashed #2a4a86;border-radius:14px;}
.stButton>button{border-radius:10px;border:1px solid var(--line);background:#13203c;color:var(--text);}
.stButton>button:hover{border-color:var(--cyan);color:var(--cyan);}
[data-testid="stChatMessage"]{background:var(--panel);border:1px solid var(--line);border-radius:14px;}
[data-testid="stImage"] img{border-radius:12px;border:1px solid var(--line);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------- helpers --
def card(label, value, sub=""):
    return (f'<div class="card stat"><div class="k">{html.escape(label)}</div><div class="v">{value}</div>'
            f'<div class="s">{html.escape(sub)}</div></div>')


def header(step, title, sub):
    st.markdown(f'<div class="step">{html.escape(step)}</div><div class="page-title">{html.escape(title)}</div>'
                f'<div class="page-sub">{html.escape(sub)}</div>', unsafe_allow_html=True)


def chips_html(idx, with_pct=False):
    out = []
    for i in sorted(idx, key=lambda i: -probs[i]):
        cls = "chip" if levels[i] == 2 else "chip maybe"
        pct = f" · {probs[i] * 100:.0f}%" if with_pct else ""
        out.append(f'<span class="{cls}">{html.escape(labels[i])}{pct}{"" if levels[i] == 2 else " (possible)"}</span>')
    return "".join(out)


def go(page):
    st.session_state["page"] = page


def ckpt_stamp():
    try:
        s = CHECKPOINT_PATH.stat()
        return (s.st_mtime_ns, s.st_size)
    except OSError:
        return None


@st.cache_resource(show_spinner="Preparing the analysis engine...", max_entries=1)
def _load(stamp):
    return load_checkpoint(CHECKPOINT_PATH, get_device())


def get_engine():
    stamp = ckpt_stamp()
    if stamp is None:
        return None, None, "The analysis engine is not trained yet. Run 02_CheXpertAI_Training.ipynb first, then refresh this page."
    try:
        model, meta = _load(stamp)
        return model, meta, None
    except Exception as exc:
        return None, None, f"The saved analysis engine cannot be loaded: {exc}"


@st.cache_data(show_spinner="Analysing X-ray...", max_entries=8)
def _predict(img_bytes, stamp):
    model, meta = _load(stamp)
    return predict(model, Image.open(io.BytesIO(img_bytes)).convert("RGB"), meta)


@st.cache_data(show_spinner=False, max_entries=8)
def _guard(img_bytes, stamp):
    model, meta = _load(stamp)
    return check_input(model, Image.open(io.BytesIO(img_bytes)).convert("RGB"), meta)


@st.cache_data(show_spinner="Computing heat-map...", max_entries=16)
def _cam(img_bytes, index, stamp):
    model, meta = _load(stamp)
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return overlay_cam(image, gradcam_map(model, image, meta, index))


def open_image(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def need_ready(err, img_bytes):
    if err:
        st.error(err)
        return False
    if img_bytes is None:
        st.info("Upload a chest X-ray on the **X-ray Analysis** page first.")
        st.button("Go to X-ray Analysis", on_click=go, args=("X-ray Analysis",))
        return False
    if probs is None:
        st.warning("The uploaded image does not look like a chest X-ray, so there is nothing to show here. "
                   "Upload a frontal chest X-ray on the **X-ray Analysis** page.")
        st.button("Go to X-ray Analysis", on_click=go, args=("X-ray Analysis",))
        return False
    return True


# ------------------------------------------------------------------- state --
model, meta, engine_err = get_engine()
stamp = ckpt_stamp()
labels = list(meta["labels"]) if meta else []
data = st.session_state.get("img")
name, img_bytes = (data["name"], data["bytes"]) if data else (None, None)
guard = _guard(img_bytes, stamp) if (model is not None and img_bytes is not None) else None
not_xray = bool(guard and not guard["ok"])
blocked = not_xray and not st.session_state.get("allow_ood", False)
probs = _predict(img_bytes, stamp) if (model is not None and img_bytes is not None and not blocked) else None
levels = finding_levels(probs, meta) if probs is not None else None
likely = [i for i in range(len(labels)) if levels is not None and levels[i] == 2]
possible = [i for i in range(len(labels)) if levels is not None and levels[i] == 1]
flagged = likely + possible

# ----------------------------------------------------------------- sidebar --
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">🫁</div><div><div class="name">CheXpertAI</div>'
                '<div class="tag">Chest X-ray analysis</div></div></div>', unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}", label_visibility="collapsed", key="page")
    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    ok = model is not None
    st.markdown(card("System", f'<span class="dot" style="background:var({"--ok" if ok else "--warn"})"></span>{"Ready" if ok else "Not ready"}',
                     "Upload an X-ray to begin" if ok and not name else ("Image loaded" if ok else "Training required")),
                unsafe_allow_html=True)
    st.markdown('<p class="note" style="margin-top:1rem">Educational project. Results are probabilities estimated by a computer program, '
                'not a diagnosis, and must not be used for medical decisions. Do not upload images that show a name or other personal data.</p>', unsafe_allow_html=True)

# --------------------------------------------------------------- page 1 ----
if page == "X-ray Analysis":
    header("Step 1 of 4", "X-ray Analysis", "Upload a frontal chest X-ray (JPG or PNG) to analyse it.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("Image", html.escape(name[:24]) if name else "None", "uploaded" if name else "waiting for upload"), unsafe_allow_html=True)
    top = labels[int(probs.argmax())] if probs is not None else "-"
    c2.markdown(card("Highest probability", f'<span class="accent">{html.escape(top)}</span>',
                     f"{probs.max():.1%}" if probs is not None else "after upload"), unsafe_allow_html=True)
    c3.markdown(card("Findings detected", str(len(flagged)) if probs is not None else "-",
                     f"{len(likely)} likely, {len(possible)} possible" if probs is not None else "after upload"), unsafe_allow_html=True)
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="sec">Upload</div>', unsafe_allow_html=True)
            f = st.file_uploader("Chest X-ray (JPG / PNG)", type=["jpg", "jpeg", "png"], label_visibility="collapsed",
                                 key=f"uploader_{st.session_state.get('up_n', 0)}")
            if f is not None:
                raw = f.getvalue()
                if not st.session_state.get("img") or st.session_state["img"]["bytes"] != raw:
                    st.session_state["img"] = {"name": f.name, "bytes": raw}
                    st.session_state["allow_ood"] = False
                    st.rerun()
            if name and st.button("Remove image"):
                st.session_state.pop("img", None)
                st.session_state["allow_ood"] = False
                st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1   # resets the uploader widget
                st.rerun()
        if blocked:
            with st.container(border=True):
                st.markdown('<div class="sec">This does not look like a chest X-ray</div>', unsafe_allow_html=True)
                st.markdown('<p class="note">The image is very different from the chest X-rays this system works with, so no result '
                            'is shown. Upload a frontal chest X-ray (JPG or PNG).</p>', unsafe_allow_html=True)
                st.checkbox("Analyse anyway (the results will be unreliable)", key="allow_ood")
        elif not_xray:
            st.warning("This image does not look like a chest X-ray. The results below are unreliable.")
        if probs is not None:
            with st.container(border=True):
                st.markdown('<div class="sec">Result summary</div>', unsafe_allow_html=True)
                if flagged:
                    st.markdown(chips_html(flagged, with_pct=True) + '<p class="note" style="margin-top:.6rem">Likely: a clear sign was seen. '
                                'Possible: a weaker sign, worth mentioning to a doctor.</p>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="chip none">No finding detected</span>', unsafe_allow_html=True)
                st.button("View all probabilities  →", on_click=go, args=("Prediction Results",))
                st.button("See the heat-map  →", on_click=go, args=("Grad-CAM",))
    with right:
        with st.container(border=True):
            st.markdown(f'<div class="sec">X-ray preview<small>{html.escape(name or "")}</small></div>', unsafe_allow_html=True)
            if img_bytes:
                st.image(open_image(img_bytes), width=470)
            else:
                st.markdown('<p class="note">No image uploaded yet.</p>', unsafe_allow_html=True)
    if engine_err:
        st.error(engine_err)

# --------------------------------------------------------------- page 2 ----
elif page == "Prediction Results":
    header("Step 2 of 4", "Prediction Results", "Estimated probability of each finding for your X-ray.")
    if need_ready(engine_err, img_bytes):
        left, right = st.columns([1, 1.7], gap="large")
        with left:
            with st.container(border=True):
                st.markdown(f'<div class="sec">Analysed image<small>{html.escape(name)}</small></div>', unsafe_allow_html=True)
                st.image(open_image(img_bytes), width=330)
            if flagged:
                st.markdown(f'<div class="card"><div class="sec">Findings detected</div>{chips_html(flagged)}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="card"><div class="sec">Findings detected</div><span class="chip none">None</span></div>', unsafe_allow_html=True)
            st.button("See the heat-map  →", on_click=go, args=("Grad-CAM",))
        with right:
            with st.container(border=True):
                by_prob = st.toggle("Sort by probability", value=True)
                order = sorted(range(len(labels)), key=lambda i: -probs[i]) if by_prob else range(len(labels))
                rows = []
                for i in order:
                    p, lv = float(probs[i]), int(levels[i])
                    badge = ['', '<span class="badge maybe">possible</span>', '<span class="badge">likely</span>'][lv]
                    rows.append(f'<div class="row"><span class="n">{html.escape(labels[i])}{badge}</span><span class="p">{p * 100:.1f}%</span></div>'
                                f'<div class="bar {["", "maybe", "hit"][lv]}"><div style="width:{max(p * 100, 0.6):.1f}%"></div></div>')
                st.markdown("".join(rows), unsafe_allow_html=True)
                st.markdown('<p class="note" style="margin-top:1.1rem">Each bar shows how strong the sign of a finding is, and one X-ray can show several findings. '
                            '"Likely" means a clear sign was seen; "possible" means a weaker sign that is worth mentioning to a doctor. '
                            'These are estimates, not a diagnosis.</p>', unsafe_allow_html=True)
            with st.expander("What do these findings mean?"):
                st.markdown("".join(f'<div class="help"><b>{html.escape(l)}</b><span class="note">{html.escape(LABEL_INFO.get(l, ""))}</span></div>' for l in labels),
                            unsafe_allow_html=True)

# --------------------------------------------------------------- page 3 ----
elif page == "Grad-CAM":
    header("Step 3 of 4", "Grad-CAM heat-map", "See which regions of the X-ray influenced a finding.")
    if need_ready(engine_err, img_bytes):
        label = st.selectbox("Finding", labels, index=int(probs.argmax()), key="cam_label")
        idx = labels.index(label)
        a, b = st.columns(2, gap="large")
        with a:
            with st.container(border=True):
                st.markdown('<div class="sec">Original X-ray</div>', unsafe_allow_html=True)
                st.image(open_image(img_bytes), width=470)
        with b:
            with st.container(border=True):
                st.markdown(f'<div class="sec">{html.escape(label)}<small>probability {probs[idx] * 100:.1f}%</small></div>', unsafe_allow_html=True)
                st.image(_cam(img_bytes, idx, stamp), width=470)
                st.markdown('<div class="legend"></div><div class="note" style="display:flex;justify-content:space-between">'
                            '<span>low influence</span><span>high influence</span></div>', unsafe_allow_html=True)
        st.markdown('<p class="note">The heat-map highlights the areas that most influenced this finding. It explains the result; it is not an outline '
                    'of a lesion, and it can be drawn even when the probability is low.</p>', unsafe_allow_html=True)
        st.button("Ask the assistant  →", on_click=go, args=("AI Chatbot",))

# --------------------------------------------------------------- page 4 ----
else:
    header("Step 4 of 4", "AI Chatbot", "Ask about chest findings or the results for your image.")
    key = chatbot.get_api_key()
    if not key:
        st.markdown('<div class="card"><div class="sec">Connect the assistant (one minute)</div>'
                    '<ol class="note" style="line-height:1.9"><li>Create a free key at <b>console.groq.com/keys</b></li>'
                    '<li>Copy <code>.env.example</code> to <code>.env</code> in the project folder</li>'
                    '<li>Paste the key after <code>GROQ_API_KEY=</code> and save the file</li>'
                    '<li>Come back here and press the button below - no restart needed</li></ol></div>', unsafe_allow_html=True)
        st.button("I added my key - check again")
    else:
        top_row = st.columns([3, 1])
        top_row[0].markdown(f'<p class="note"><span class="dot" style="background:var(--ok)"></span>Assistant key found · context: '
                            f'{"results for <b>" + html.escape(name) + "</b>" if probs is not None else "no X-ray analysed yet"}</p>', unsafe_allow_html=True)
        if top_row[1].button("Check connection"):
            ok_, msg = chatbot.test_connection(key)
            (st.success if ok_ else st.error)(msg)
        history = st.session_state.setdefault("chat", [])
        if not history:
            cols = st.columns(len(SUGGESTIONS))
            for c, q in zip(cols, SUGGESTIONS):
                if c.button(q, key=f"sug_{q}"):
                    st.session_state["queued_q"] = q
                    st.rerun()
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        question = st.chat_input("Ask about a finding or your result...") or st.session_state.pop("queued_q", None)
        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            summary = chatbot.load_eval_summary()
            system = chatbot.build_system_prompt(meta, probs, levels, summary, chatbot.retrieve_context(question, meta, summary, key),
                                                 rejected=blocked)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        answer = chatbot.ask(history, system, key)
                    except Exception as exc:
                        answer = chatbot.friendly_error(exc)
                st.markdown(answer)
            history.append({"role": "assistant", "content": answer})
        if history and st.button("Clear conversation"):
            st.session_state["chat"] = []
            st.rerun()
