"""
tagfill_app.py  -  TagFill, Streamlit interface
===============================================

Everything runs on your computer. The language model is called on localhost only (Ollama),
and your personal data is stored encrypted on disk.

Install:
    pip install streamlit pdfplumber cryptography requests pandas
    ollama pull llama3            # and keep Ollama running

Run:
    streamlit run tagfill_app.py

What it does
  1. Extract   : upload a FILLED form (PDF or .txt). The local model replaces personal values by tags,
                 the app recovers the (tag, value) pairs from the original text by pattern matching
                 (the model never writes your values back), you review them, then they are saved
                 to an encrypted profile.
  2. Fill      : upload a form. If it has no tags yet (a blank form), the local model tags its empty
                 fields first. Known tags are filled from your profile, unknown ones are shown in a
                 table so you can type them (and optionally save them for next time).
  3. Profile   : view / edit / delete your saved data, add the predefined fields, export a backup.

No OCR: scanned PDFs without a text layer are rejected with a clear message.

Storage: ~/.tagfill/profile.enc (override with the TAGFILL_HOME environment variable).
Encryption: key derived from your passphrase with scrypt, data encrypted with Fernet
(AES-128-CBC + HMAC-SHA256). There is NO passphrase recovery.
"""

import base64
import hashlib
import html
import io
import json
import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pdfplumber
import requests
import streamlit as st
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

# ───────────────────────── constants ─────────────────────────

TAG_RE = re.compile(r"\[user_[^\]\s]+\]")
AR_RE = re.compile(r"[\u0600-\u06FF]")
PAGE_MARK = "── Page {} ──────────────────────────────"

HOME = Path(os.environ.get("TAGFILL_HOME", Path.home() / ".tagfill"))
PROFILE_PATH = HOME / "profile.enc"

# Predefined fields offered in the profile (the user can add more).
DEFAULT_TAGS = [
    "user_nom", "user_prenom", "user_nom_complet", "user_date_naissance",
    "user_lieu_naissance", "user_wilaya_naissance", "user_adresse", "user_commune",
    "user_telephone", "user_email", "user_num_immatriculation", "user_num_piece_identite",
    "user_profession", "user_nationalite", "user_situation_familiale", "user_sexe",
]

# Words that mean "this is about somebody else": never suggest the user's own value for them.
ROLE_TOKENS = {"medecin", "employeur", "conjoint", "enfant", "temoin", "tiers", "defunt", "victime",
               "beneficiaire", "proprietaire", "declarant", "precedent", "precedente", "actuel",
               "actuelle", "accident", "malade", "parents", "pere", "mere"}

# ───────────────────────── encrypted profile ─────────────────────────
# profile = { "user_nom": {"lat": "Kassimi", "ar": "قاسمي"}, "user_telephone": {"lat": "0551234567"}, ... }
# "lat" = Latin script / digits, "ar" = Arabic script. Lets one tag fill both French and Arabic forms.


def value_script(v: str) -> str:
    return "ar" if AR_RE.search(v) else "lat"


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    kdf = Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1)
    return base64.urlsafe_b64encode(kdf.derive(passphrase.encode("utf-8")))


def save_profile(profile: dict, key: bytes, salt: bytes, path: Path = PROFILE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    token = Fernet(key).encrypt(json.dumps({"v": 1, "profile": profile}, ensure_ascii=False).encode("utf-8"))
    payload = {"v": 1, "kdf": "scrypt-n32768-r8-p1", "salt": base64.b64encode(salt).decode(),
               "token": token.decode()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(path)


def create_profile(passphrase: str, path: Path = PROFILE_PATH):
    salt = os.urandom(16)
    key = _derive_key(passphrase, salt)
    save_profile({}, key, salt, path)
    return {}, key, salt


def unlock_profile(passphrase: str, path: Path = PROFILE_PATH):
    data = json.loads(path.read_text(encoding="utf-8"))
    salt = base64.b64decode(data["salt"])
    key = _derive_key(passphrase, salt)
    try:
        plain = Fernet(key).decrypt(data["token"].encode())
    except InvalidToken:
        raise ValueError("Wrong passphrase, or the profile file is damaged.")
    profile = json.loads(plain.decode("utf-8"))["profile"]
    # tolerate plain-string values
    for t, v in list(profile.items()):
        if isinstance(v, str):
            profile[t] = {value_script(v): v}
    return profile, key, salt


# ───────────────────────── PDF / text helpers ─────────────────────────

def extract_pdf_text(data: bytes) -> str:
    """Plain text layer only (no OCR). Same page-marker format as the evaluated forms."""
    lines = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            lines.append(PAGE_MARK.format(i))
            lines.append((page.extract_text() or "").strip())
    return "\n".join(lines)


def read_upload(name: str, raw: bytes) -> str:
    if name.lower().endswith(".pdf"):
        return extract_pdf_text(raw)
    return raw.decode("utf-8", errors="replace")


def has_text_layer(text: str) -> bool:
    body = "\n".join(l for l in text.splitlines() if not l.startswith("── Page"))
    return len(re.findall(r"[A-Za-z\u0600-\u06FF0-9]", body)) >= 30


def strip_fences(t: str) -> str:
    return "\n".join(l for l in t.splitlines() if not l.strip().startswith("```")).strip("\n")


def normalise_tag(t: str) -> str:
    t = unicodedata.normalize("NFKD", str(t).strip().strip("[]").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9_]+", "_", t).strip("_")
    return t if t.startswith("user_") else "user_" + t


def tag_tokens(tag: str) -> set:
    return {x for x in normalise_tag(tag).split("_") if x and x not in {"user", "ar"}}


def suggest(tag: str, profile: dict):
    """Closest profile tag for an unknown tag, never across roles (doctor vs me)."""
    tt = tag_tokens(tag)
    best, best_score = None, 0.0
    for cand in profile:
        ct = tag_tokens(cand)
        if (tt & ROLE_TOKENS) != (ct & ROLE_TOKENS):
            continue
        a, b = tt - ROLE_TOKENS, ct - ROLE_TOKENS
        if not a or not b:
            continue
        score = len(a & b) / len(a | b)
        if score > best_score:
            best, best_score = cand, score
    return best if best_score >= 0.5 else None


# ───────────────────────── recover values from original vs tagged ─────────────────────────

def _line_regex(tagged_line: str) -> str:
    """Regex that matches the ORIGINAL line: literal text kept, each tag becomes a capture group."""
    parts = TAG_RE.split(tagged_line.strip())
    out = []
    for p in parts:
        words = p.split()
        if not words:
            core = r"\s+" if p.isspace() else ""
        else:
            core = r"\s+".join(re.escape(w) for w in words)
            if p[:1].isspace():
                core = r"\s*" + core
            if p[-1:].isspace():
                core += r"\s*"
        out.append(core)
    return r"\s*" + "(.+?)".join(out) + r"\s*"


def recover_values(original: str, tagged: str):
    """
    Returns (pairs, failed_lines).
    pairs  : [{"tag", "value", "script"}]  values read from the ORIGINAL text, never from the model.
    failed : tagged lines whose original line could not be found (model changed the text).
    """
    orig = original.splitlines()
    tlines = tagged.splitlines()
    same = len(tlines) == len(orig)          # model kept the line structure: line i <-> line i
    pairs, failed, start = [], [], 0
    for i, tl in enumerate(tlines):
        tags = [t[1:-1] for t in TAG_RE.findall(tl)]
        if not tags:
            continue
        rx = re.compile(_line_regex(tl))
        m, idx = None, None
        order = ([i] if same else []) + list(range(start, len(orig))) + list(range(0, start))
        for j in order:
            m = rx.fullmatch(orig[j])
            if m:
                idx = j
                break
        if not m:
            failed.append(tl)
            continue
        start = idx + 1
        for tag, val in zip(tags, m.groups()):
            val = val.strip()
            if val:
                pairs.append({"tag": tag, "value": val, "script": value_script(val)})
    return pairs, failed


# ───────────────────────── fill ─────────────────────────

def _pick(variants, script):
    if not variants:
        return ""
    return variants.get(script) or variants.get("ar" if script == "lat" else "lat") or ""


def fill_text(tagged: str, profile: dict):
    """Replace tags by profile values. Script of the label on the line decides Arabic vs Latin value."""
    missing, out = set(), []
    for line in tagged.splitlines():
        script = "ar" if AR_RE.search(TAG_RE.sub("", line)) else "lat"

        def rep(m, script=script):
            tag = m.group(0)[1:-1]
            v = _pick(profile.get(tag), script)
            if not v:
                missing.add(tag)
                return m.group(0)
            return v

        out.append(TAG_RE.sub(rep, line))
    return "\n".join(out), missing


def to_html(text: str, title: str = "TagFill form") -> str:
    body = "\n".join(f'<div dir="auto">{html.escape(l) or "&nbsp;"}</div>' for l in text.splitlines())
    return ("<!doctype html><html><head><meta charset=\"utf-8\"><title>" + html.escape(title) + "</title>"
            "<style>body{font-family:sans-serif;max-width:820px;margin:2rem auto;line-height:1.7}"
            "@media print{body{margin:0}}</style></head><body>" + body + "</body></html>")


# ───────────────────────── local model (Ollama) ─────────────────────────

RULES = """Rules:
1. Keep every label and all other text exactly as it is, including line breaks and page markers.
2. The same field always gets the same tag, even if its value appears in both Arabic and French.
3. For other people (doctor, employer, child, spouse, witness, third party) add the role to the tag,
   for example [user_nom_medecin], [user_adresse_employeur], [user_nom_complet_temoin_1].
4. Do not tag yes/no answers, ticked boxes, form codes, or printed template text.
5. Do not invent values, do not translate, and add no commentary or code fences.
Output ONLY the form text."""

FILLED_PROMPT = """You anonymise administrative forms written in Arabic, French, or both.
You receive the text of a FILLED form. Replace every personal value (names, dates tied to the person,
places, addresses, ID / registration / account numbers, phone numbers, emails, employer details,
professions, medical details written in free text) with a tag [user_<field>], where <field> is a
short French snake_case name for the field.

{vocab}

""" + RULES + """

Example input:
Nom : Kassimi
Prénoms : Zakaria
Né(e) le : 02/03/1985 à : Blida
الاسم : زكرياء
Example output:
Nom : [user_nom]
Prénoms : [user_prenom]
Né(e) le : [user_date_naissance] à : [user_lieu_naissance]
الاسم : [user_prenom]
"""

BLANK_PROMPT = """You prepare BLANK administrative forms written in Arabic, French, or both.
You receive the text of an EMPTY form. After every label that asks for personal data about the
person filling it in (name, dates, places, addresses, ID / registration / account numbers, phone,
email, profession, employer, bank details), write a tag [user_<field>] in the empty space where the
answer goes. <field> is a short French snake_case name.

{vocab}

""" + RULES + """
6. Add tags only: never delete, move or reword the existing text.
7. Leave untouched: parts reserved for the administration, stamps, signatures, 'Fait à / le' lines,
   and any label that already has a value or a tag.

Example input:
Nom :
Prénoms :
Né(e) le :                à :
الاسم :
Example output:
Nom : [user_nom]
Prénoms : [user_prenom]
Né(e) le : [user_date_naissance]  à : [user_lieu_naissance]
الاسم : [user_prenom]
"""


def vocab_line(profile: dict) -> str:
    tags = list(dict.fromkeys(list(profile) + DEFAULT_TAGS))[:60]
    return ("Preferred tags (reuse them whenever the field matches, otherwise create a new "
            "[user_<field>] tag): " + ", ".join(f"[{t}]" for t in tags))


def is_local(url: str) -> bool:
    return (urlparse(url).hostname or "") in ("localhost", "127.0.0.1", "::1")


def ollama_models(url: str):
    try:
        r = requests.get(url.rstrip("/") + "/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None


def call_llm(url: str, model: str, system: str, text: str) -> str:
    if not is_local(url):
        raise RuntimeError("Refusing to send your data to a server that is not on this computer.")
    ctx = int(min(16384, max(4096, 1500 + 2 * len(text))))
    r = requests.post(url.rstrip("/") + "/api/chat", timeout=90000000, json={
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        "options": {"temperature": 0, "num_ctx": ctx}})
    r.raise_for_status()
    return strip_fences(r.json()["message"]["content"])


# ───────────────────────── Streamlit UI ─────────────────────────

def _cell(x) -> str:
    """Text from a data_editor cell: None / NaN become an empty string."""
    return "" if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x).strip()


def _flag(x) -> bool:
    return False if x is None or pd.isna(x) else bool(x)


def _bump():
    st.session_state["p_ver"] = st.session_state.get("p_ver", 0) + 1


def _persist():
    save_profile(st.session_state["profile"], st.session_state["key"], st.session_state["salt"])
    _bump()


def sidebar():
    with st.sidebar:
        st.header("🔒 Your profile")
        if st.session_state.get("unlocked"):
            st.success(f"Unlocked · {len(st.session_state['profile'])} tags saved")
            if st.button("Lock now"):
                for k in ("unlocked", "profile", "key", "salt"):
                    st.session_state.pop(k, None)
                st.rerun()
        elif PROFILE_PATH.exists():
            pw = st.text_input("Passphrase", type="password", key="pw_unlock")
            if st.button("Unlock", type="primary"):
                try:
                    p, k, s = unlock_profile(pw)
                    st.session_state.update(profile=p, key=k, salt=s, unlocked=True)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        else:
            st.info("No profile yet. Choose a passphrase to create an encrypted one. "
                    "**It cannot be recovered if you forget it.**")
            p1 = st.text_input("New passphrase (8+ characters)", type="password", key="pw_new1")
            p2 = st.text_input("Repeat passphrase", type="password", key="pw_new2")
            if st.button("Create profile", type="primary"):
                if len(p1) < 8:
                    st.error("Use at least 8 characters.")
                elif p1 != p2:
                    st.error("The two passphrases differ.")
                else:
                    p, k, s = create_profile(p1)
                    st.session_state.update(profile=p, key=k, salt=s, unlocked=True)
                    st.rerun()

        st.header("🧠 Local model")
        url = st.text_input("Ollama address", value="http://localhost:11434", key="ollama_url")
        if not is_local(url):
            st.error("This address is not on your computer: the app will refuse to use it.")
        models = ollama_models(url)
        if models is None:
            st.warning("Ollama not reachable. Start it, then pull a model: `ollama pull llama3`.")
            model = st.text_input("Model name", value="llama3", key="model_name")
        else:
            default = next((i for i, m in enumerate(models) if m.startswith("llama3")), 0)
            model = st.selectbox("Model", models or ["llama3"], index=default if models else 0, key="model_sel")
            st.caption("🟢 Ollama connected · data stays on this computer")
        return url, model


def tab_extract(url, model):
    st.subheader("Extract your data from a filled form")
    st.write("Upload a form you already filled in. The local model tags it, the app reads your values "
             "from the original text, and you choose what to save in your encrypted profile.")
    up = st.file_uploader("Filled form (PDF or .txt)", type=["pdf", "txt"], key="up_extract")
    if not up:
        return
    raw = up.getvalue()
    text = read_upload(up.name, raw)
    if not has_text_layer(text):
        st.error("No readable text in this file. It is probably a scan; this version has no OCR.")
        return
    doc_id = hashlib.sha256(raw).hexdigest()[:12]
    with st.expander("Text read from the file"):
        st.text(text)
    if st.button("🏷️ Tag with the local model", type="primary", key="btn_tag_filled"):
        try:
            with st.spinner("The local model is working (this can take a minute)…"):
                tagged = call_llm(url, model, FILLED_PROMPT.format(vocab=vocab_line(st.session_state["profile"])), text)
            pairs, failed = recover_values(text, tagged)
            st.session_state["x_res"] = dict(id=doc_id, tagged=tagged, pairs=pairs, failed=failed, text=text)
        except (requests.RequestException, RuntimeError) as e:
            st.error(f"Could not run the model: {e}")
    res = st.session_state.get("x_res")
    if not res or res["id"] != doc_id:
        return

    st.success(f"{len(res['pairs'])} value(s) recovered.")
    leaks = sorted({p["value"] for p in res["pairs"] if len(p["value"]) >= 4 and p["value"] in res["tagged"]})
    if leaks:
        st.warning("These values still appear in the tagged text, check before sharing it: " + ", ".join(leaks))
    if res["failed"]:
        with st.expander(f"⚠️ {len(res['failed'])} tagged line(s) could not be matched to the original"):
            st.caption("The model changed these lines, so their values were not recovered. "
                       "Add them by hand in the table below if you need them.")
            st.code("\n".join(res["failed"]))
    with st.expander("Tagged version (no personal values)"):
        st.text(res["tagged"])
        st.download_button("Download tagged text", res["tagged"], file_name="tagged_" + Path(up.name).stem + ".txt")

    profile = st.session_state["profile"]
    rows = []
    for p in res["pairs"]:
        old = (profile.get(p["tag"]) or {}).get(p["script"], "")
        status = "new" if not old else ("same" if old == p["value"] else "differs from saved")
        rows.append(dict(save=status != "differs from saved", tag=p["tag"], value=p["value"],
                         script=p["script"], saved_value=old, status=status))
    df = pd.DataFrame(rows, columns=["save", "tag", "value", "script", "saved_value", "status"])
    st.markdown("**Review, correct, then save**")
    edited = st.data_editor(df, hide_index=True, num_rows="dynamic",
                            disabled=["script", "saved_value", "status"],
                            key=f"x_editor_{doc_id}_{st.session_state.get('p_ver', 0)}")
    if st.button("💾 Save ticked rows to my encrypted profile", key="btn_save_x"):
        n = 0
        for _, r in edited.iterrows():
            tag, v = _cell(r.get("tag")), _cell(r.get("value"))
            if _flag(r.get("save")) and tag and v:
                profile.setdefault(normalise_tag(tag), {})[value_script(v)] = v
                n += 1
        _persist()
        st.success(f"{n} value(s) saved (encrypted).")
        st.rerun()


def tab_fill(url, model):
    st.subheader("Fill a form from your profile")
    st.write("Upload a form. A blank form is tagged by the local model first; a form that already has "
             "`[user_…]` tags is used directly.")
    up = st.file_uploader("Form to fill (PDF or .txt)", type=["pdf", "txt"], key="up_fill")
    if not up:
        return
    raw = up.getvalue()
    text = read_upload(up.name, raw)
    if not has_text_layer(text):
        st.error("No readable text in this file. It is probably a scan; this version has no OCR.")
        return
    doc_id = hashlib.sha256(raw).hexdigest()[:12]
    profile = st.session_state["profile"]

    tagged = st.session_state.get(f"tagged_{doc_id}")
    if tagged is None and TAG_RE.search(text):
        tagged = text
    if tagged is None:
        st.info("This form has no tags yet. The local model can tag its empty fields.")
        if st.button("🏷️ Tag this form", type="primary", key="btn_tag_blank"):
            try:
                with st.spinner("The local model is working (this can take a minute)…"):
                    out = call_llm(url, model, BLANK_PROMPT.format(vocab=vocab_line(profile)), text)
                if not TAG_RE.search(out):
                    st.error("The model did not add any tag. Try again or use a larger model.")
                else:
                    st.session_state[f"tagged_{doc_id}"] = out
                    st.rerun()
            except (requests.RequestException, RuntimeError) as e:
                st.error(f"Could not run the model: {e}")
        return

    tags = list(dict.fromkeys(t[1:-1] for t in TAG_RE.findall(tagged)))
    rows = []
    for t in tags:
        v, status = profile.get(t), "from profile"
        if not v:
            s = suggest(t, profile)
            if s:
                v, status = profile[s], f"suggested from {s}: check it"
            else:
                v, status = {}, "missing: type it"
        rows.append(dict(tag=t, latin=(v or {}).get("lat", ""), arabic=(v or {}).get("ar", ""), status=status))
    df = pd.DataFrame(rows, columns=["tag", "latin", "arabic", "status"])
    st.markdown(f"**{len(tags)} field(s) in this form.** Fix or complete the values, the preview updates.")
    edited = st.data_editor(df, hide_index=True, disabled=["tag", "status"],
                            column_config={"latin": "Latin / French value", "arabic": "Arabic value"},
                            key=f"f_editor_{doc_id}_{st.session_state.get('p_ver', 0)}")

    work = {r["tag"]: {"lat": _cell(r.get("latin")), "ar": _cell(r.get("arabic"))}
            for _, r in edited.iterrows()}
    filled, missing = fill_text(tagged, work)
    if missing:
        st.warning("Still empty: " + ", ".join(sorted(missing)))
    st.text_area("Preview", filled, height=420, disabled=True)
    stem = Path(up.name).stem
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Text (.txt)", filled, file_name=f"filled_{stem}.txt")
    c2.download_button("⬇️ HTML (print to PDF from the browser)", to_html(filled, stem),
                       file_name=f"filled_{stem}.html", mime="text/html")
    if c3.button("💾 Save new values to my profile", key="btn_save_f"):
        n = 0
        for t, v in work.items():
            for sc in ("lat", "ar"):
                if v[sc] and (profile.get(t) or {}).get(sc) != v[sc]:
                    profile.setdefault(t, {})[sc] = v[sc]
                    n += 1
        _persist()
        st.success(f"{n} value(s) saved (encrypted).")
        st.rerun()


def tab_profile():
    st.subheader("Your saved data")
    st.caption("Stored encrypted on this computer. Edit a cell, add a row, or delete rows, then save. "
               "Empty rows for the predefined fields are added for you.")
    profile = st.session_state["profile"]
    rows = [dict(tag=t, latin=v.get("lat", ""), arabic=v.get("ar", "")) for t, v in sorted(profile.items())]
    rows += [dict(tag=t, latin="", arabic="") for t in DEFAULT_TAGS if t not in profile]
    df = pd.DataFrame(rows, columns=["tag", "latin", "arabic"])
    edited = st.data_editor(df, hide_index=True, num_rows="dynamic",
                            column_config={"latin": "Latin / French value", "arabic": "Arabic value"},
                            key=f"p_editor_{st.session_state.get('p_ver', 0)}")
    if st.button("💾 Save profile", type="primary", key="btn_save_p"):
        new = {}
        for _, r in edited.iterrows():
            tag = _cell(r.get("tag"))
            lat, ar = _cell(r.get("latin")), _cell(r.get("arabic"))
            if tag and (lat or ar):
                d = {}
                if lat:
                    d["lat"] = lat
                if ar:
                    d["ar"] = ar
                new[normalise_tag(tag)] = d
        st.session_state["profile"] = new
        _persist()
        st.success("Profile saved (encrypted).")
        st.rerun()

    st.divider()
    if PROFILE_PATH.exists():
        st.download_button("⬇️ Download encrypted backup", PROFILE_PATH.read_bytes(),
                           file_name="tagfill_profile_backup.enc")
    with st.expander("Danger zone"):
        sure = st.checkbox("I understand the profile will be permanently deleted", key="chk_del")
        if st.button("Delete my profile", disabled=not sure, key="btn_del"):
            PROFILE_PATH.unlink(missing_ok=True)
            for k in ("unlocked", "profile", "key", "salt"):
                st.session_state.pop(k, None)
            st.rerun()


def main():
    st.set_page_config(page_title="TagFill", page_icon="🏷️", layout="wide")
    st.title("🏷️ TagFill")
    st.caption("Tag forms with a local model, keep your data encrypted, fill new forms automatically.")
    url, model = sidebar()
    if not st.session_state.get("unlocked"):
        st.info("👈 Unlock or create your encrypted profile in the sidebar to start.")
        st.stop()
    t1, t2, t3 = st.tabs(["1 · Extract from a filled form", "2 · Fill a form", "Profile"])
    with t1:
        tab_extract(url, model)
    with t2:
        tab_fill(url, model)
    with t3:
        tab_profile()


if __name__ == "__main__":
    main()
