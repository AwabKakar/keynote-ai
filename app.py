import streamlit as st
import pandas as pd
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from workflow import (
    LESSONS, calculate_metrics, analyze_weaknesses,
    generate_custom_lesson, generate_coaching, build_fallback_lesson
)

st.set_page_config(page_title="KeyNote AI", page_icon="⌨️", layout="wide")

# ---------- Storage: Supabase in deployment, SQLite locally ----------
def get_supabase():
    try:
        url = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", ""))
        key = st.secrets.get("SUPABASE_SERVICE_ROLE_KEY", os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""))
    except Exception:
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    if url and key:
        from supabase import create_client
        return create_client(url, key)
    return None

SUPABASE = get_supabase()
DB_PATH = "keynote_ai.db"

def init_sqlite():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, username TEXT, lesson_id TEXT, lesson_title TEXT,
            is_custom INTEGER, wpm REAL, accuracy REAL, duration REAL,
            errors INTEGER, created_at TEXT, weak_letters TEXT, weak_patterns TEXT,
            confusion_pairs TEXT, typed_chars INTEGER
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS custom_lessons (
            id TEXT PRIMARY KEY, username TEXT, title TEXT, tip TEXT, passage TEXT,
            target_patterns TEXT, created_at TEXT
        )""")

def save_session(row):
    if SUPABASE:
        SUPABASE.table("sessions").insert(row).execute()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""INSERT INTO sessions VALUES
            (:id,:username,:lesson_id,:lesson_title,:is_custom,:wpm,:accuracy,
             :duration,:errors,:created_at,:weak_letters,:weak_patterns,
             :confusion_pairs,:typed_chars)""", row)

def load_sessions(username):
    if SUPABASE:
        result = (SUPABASE.table("sessions").select("*")
                  .eq("username", username).order("created_at", desc=True).limit(300).execute())
        return result.data or []
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM sessions WHERE username=? ORDER BY created_at DESC LIMIT 300",
                            (username,)).fetchall()
    return [dict(r) for r in rows]

def save_custom(row):
    if SUPABASE:
        SUPABASE.table("custom_lessons").insert(row).execute()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""INSERT INTO custom_lessons VALUES
            (:id,:username,:title,:tip,:passage,:target_patterns,:created_at)""", row)

def load_custom(username):
    if SUPABASE:
        result = (SUPABASE.table("custom_lessons").select("*")
                  .eq("username", username).order("created_at", desc=True).limit(100).execute())
        return result.data or []
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM custom_lessons WHERE username=? ORDER BY created_at DESC",
                            (username,)).fetchall()
    return [dict(r) for r in rows]

def delete_user_data(username):
    if SUPABASE:
        SUPABASE.table("sessions").delete().eq("username", username).execute()
        SUPABASE.table("custom_lessons").delete().eq("username", username).execute()
    else:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM sessions WHERE username=?", (username,))
            conn.execute("DELETE FROM custom_lessons WHERE username=?", (username,))

if not SUPABASE:
    init_sqlite()

# ---------- Styling ----------
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #0b1220 0%, #111b2e 55%, #101827 100%); color:#f4f7fb;}
[data-testid="stSidebar"] {background:#0a1020;}
.block-container {padding-top:2rem; max-width:1200px;}
.hero {padding:24px 28px; border:1px solid #26364f; border-radius:18px;
       background:linear-gradient(120deg,#172943,#172033); margin-bottom:18px;}
.hero h1 {margin:0; color:#f7fbff;}
.hero p {color:#b8c7dc; margin:8px 0 0;}
.metric {background:#17243a; border:1px solid #2b3b54; border-radius:14px; padding:16px;}
.small-muted {color:#9fb0c7; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

# ---------- Profile ----------
st.sidebar.markdown("## ⌨️ KeyNote AI")
st.sidebar.caption("Your personal AI typing coach")
username = st.sidebar.text_input("Your profile name", value=st.session_state.get("username", ""))
username = username.strip()
if username:
    st.session_state.username = username
else:
    st.sidebar.info("Enter a profile name to begin.")
    st.stop()

pages = ["Dashboard", "Lessons", "Practice", "Analysis", "Custom Coach", "History"]
page = st.sidebar.radio(
    "Navigate",
    pages,
    key="navigation"
)
st.sidebar.divider()
st.sidebar.caption("Your practice data is saved under this profile name.")
if not SUPABASE:
    st.sidebar.warning("Local SQLite mode: deployed data may reset when the app restarts. Configure Supabase for persistent history.")

sessions = load_sessions(username)
custom_lessons = load_custom(username)

def parse_json(value):
    try:
        return json.loads(value) if isinstance(value, str) else (value or {})
    except Exception:
        return {}

def all_weaknesses(rows):
    letter_totals, pattern_totals, confusion_totals = {}, {}, {}
    for row in rows:
        for k, v in parse_json(row.get("weak_letters")).items():
            letter_totals[k] = letter_totals.get(k, 0) + v
        for k, v in parse_json(row.get("weak_patterns")).items():
            pattern_totals[k] = pattern_totals.get(k, 0) + v
        for k, v in parse_json(row.get("confusion_pairs")).items():
            confusion_totals[k] = confusion_totals.get(k, 0) + v
    return letter_totals, pattern_totals, confusion_totals

# ---------- Dashboard ----------
if page == "Dashboard":
    st.markdown('<div class="hero"><h1>⌨️ KeyNote AI</h1><p>Your typing habits. Your weak spots. Your personalized path to improvement.</p></div>', unsafe_allow_html=True)
    completed = {r.get("lesson_id") for r in sessions if not r.get("is_custom")}
    avg_wpm = sum(float(r.get("wpm", 0)) for r in sessions) / max(len(sessions), 1)
    avg_acc = sum(float(r.get("accuracy", 0)) for r in sessions) / max(len(sessions), 1)
    best_wpm = max([float(r.get("wpm", 0)) for r in sessions] or [0])
    cols = st.columns(4)
    for col, label, value in zip(cols, ["Sessions", "Lessons practised", "Average WPM", "Best WPM"],
                                 [len(sessions), len(completed), f"{avg_wpm:.1f}", f"{best_wpm:.1f}"]):
        with col:
            st.metric(label, value)
    st.subheader("Your learning path")
    st.progress(min(len(completed) / len(LESSONS), 1.0), text=f"{len(completed)} of {len(LESSONS)} lessons practised")
    weak_letters, weak_patterns, _ = all_weaknesses(sessions)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Most challenging letters")
        if weak_letters:
            st.write(", ".join([f"`{k}` ({v} errors)" for k, v in sorted(weak_letters.items(), key=lambda x:x[1], reverse=True)[:5]]))
        else:
            st.info("Complete a practice session to discover your weak letters.")
    with right:
        st.markdown("#### Patterns to practise")
        if weak_patterns:
            st.write(", ".join([f"`{k}` ({v} errors)" for k, v in sorted(weak_patterns.items(), key=lambda x:x[1], reverse=True)[:5]]))
        else:
            st.info("Your weak patterns will appear after practice.")
    if sessions:
        st.subheader("Recent performance")
        df = pd.DataFrame(sessions[:15])
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df = df.sort_values("created_at")
        st.line_chart(df.set_index("created_at")[["wpm", "accuracy"]])
    st.caption("Tip: practise for a few minutes every day. KeyNote AI becomes more useful as it collects more sessions.")

# ---------- Lessons ----------
elif page == "Lessons":
    st.title("📚 General typing lessons")
    st.write("Start with the home row and gradually build confidence across the keyboard.")
    completed = {r.get("lesson_id") for r in sessions if not r.get("is_custom")}
    for lesson in LESSONS:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            with c1:
                status = "✅ Practised" if lesson["id"] in completed else "🟦 Available"
                st.markdown(f"**{lesson['number']}. {lesson['title']}**  ·  {status}")
                st.caption(lesson["goal"])
                st.write("Target keys/patterns: " + lesson["targets"])
            with c2:
                if st.button("Practise", key=f"lesson_{lesson['id']}", use_container_width=True):
                    st.session_state.selected_lesson = lesson["id"]
                    st.session_state.practice_completed = False
                    st.session_state.practice_text = ""
                    st.session_state.practice_source = "general"
                    st.rerun()

# ---------- Practice ----------
elif page == "Practice":
    st.title("⌨️ Typing practice")
        # Automatically start timer when a new practice session opens
    if not st.session_state.get("practice_completed", False):
        if st.session_state.get("practice_started_at") is None:
            st.session_state.practice_started_at = datetime.now(timezone.utc).timestamp()
    if st.session_state.get("practice_source") == "custom" and st.session_state.get("active_custom"):
        selected = st.session_state.active_custom
        lesson_id, title, passages = "custom", selected["title"], [selected["passage"]]
        targets = selected.get("target_patterns", "")
    else:
        selected_id = st.session_state.get("selected_lesson", LESSONS[0]["id"])
        selected = next((x for x in LESSONS if x["id"] == selected_id), LESSONS[0])
        lesson_id, title, passages, targets = selected["id"], selected["title"], selected["passages"], selected["targets"]
    st.subheader(title)
    passage_index = st.selectbox("Choose a practice passage", range(len(passages)),
                                 format_func=lambda i: f"Passage {i+1}")
    target = passages[passage_index]
    st.info("Read the passage, start the timer, then type it as accurately as possible. Submit when finished.")
    st.markdown("**Practice passage**")
    st.code(target, language=None)
    with st.form("typing_form"):
        typed = st.text_area("Type the passage here", height=180,
                             value=st.session_state.get("practice_text", ""),
                             placeholder="Start typing the passage above...")
        submitted = st.form_submit_button("Finish session and analyse")
    if submitted:
        started = st.session_state.get("practice_started_at")
        if not started:
            st.error("Please start the timer first.")
        elif not typed.strip():
            st.error("Type something before submitting.")
        else:
            duration = max((datetime.now(timezone.utc).timestamp() - started) / 60, 1/60)
            metrics = calculate_metrics(target, typed, duration)
            analysis = analyze_weaknesses(target, typed)
            now = datetime.now(timezone.utc).isoformat()
            row = {
                "id": str(uuid.uuid4()), "username": username, "lesson_id": lesson_id,
                "lesson_title": title, "is_custom": 1 if lesson_id == "custom" else 0,
                "wpm": metrics["wpm"], "accuracy": metrics["accuracy"],
                "duration": round(duration * 60, 1), "errors": metrics["errors"],
                "created_at": now, "weak_letters": json.dumps(analysis["weak_letters"]),
                "weak_patterns": json.dumps(analysis["weak_patterns"]),
                "confusion_pairs": json.dumps(analysis["confusion_pairs"]),
                "typed_chars": len(typed)
            }
            try:
                save_session(row)
                st.session_state.last_result = {"metrics": metrics, "analysis": analysis, "title": title}
                st.session_state.last_coaching = generate_coaching(metrics, analysis)
                st.success("Session saved! Your analysis is ready.")
                st.session_state.practice_completed = False
            except Exception as e:
                st.error(f"Could not save this session: {e}")
            st.rerun()
    if st.session_state.get("last_result"):
        result = st.session_state.last_result
        st.divider()
        st.subheader("Latest session results")
        m = result["metrics"]
        a = result["analysis"]
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("WPM", f"{m['wpm']:.1f}")
        c2.metric("Accuracy", f"{m['accuracy']:.1f}%")
        c3.metric("Errors", m["errors"])
        c4.metric("Duration", f"{m['duration_seconds']:.0f}s")
        st.markdown("**Weak letters:** " + (", ".join(a["weak_letters"].keys()) or "Not enough evidence yet"))
        st.markdown("**Weak patterns:** " + (", ".join(a["weak_patterns"].keys()) or "Not enough evidence yet"))
        st.markdown("**AI coach**")
        st.write(st.session_state.get("last_coaching", "Keep practising consistently."))

# ---------- Analysis ----------
elif page == "Analysis":
    st.title("🔎 Where you struggle")
    letters, patterns, confusions = all_weaknesses(sessions)
    if not sessions:
        st.info("Complete a typing session first. Your weakness report will appear here.")
    else:
        a,b,c = st.columns(3)
        a.metric("Sessions analysed", len(sessions))
        a.metric("Weak letters found", len(letters))
        c.metric("Weak patterns found", len(patterns))
        left,right = st.columns(2)
        with left:
            st.subheader("Top weak letters")
            if letters:
                st.bar_chart(pd.Series(letters).sort_values(ascending=False).head(10))
            else: st.info("No repeated letter errors detected.")
        with right:
            st.subheader("Top weak patterns")
            if patterns:
                st.bar_chart(pd.Series(patterns).sort_values(ascending=False).head(10))
            else: st.info("No repeated pattern errors detected.")
        st.subheader("Confusion pairs")
        if confusions:
            st.dataframe(pd.DataFrame([{"Mistake":k, "Count":v} for k,v in sorted(confusions.items(), key=lambda x:x[1], reverse=True)]), use_container_width=True, hide_index=True)
        else:
            st.info("Confusion pairs will appear when a repeated substitution is detected.")
        st.caption("Weaknesses are aggregated across your saved sessions. They become more reliable as you practise.")

# ---------- Custom AI coach ----------
elif page == "Custom Coach":
    st.title("🧠 Your AI typing coach")
    letters, patterns, _ = all_weaknesses(sessions)
    top_letters = [k for k,v in sorted(letters.items(), key=lambda x:x[1], reverse=True)[:5]]
    top_patterns = [k for k,v in sorted(patterns.items(), key=lambda x:x[1], reverse=True)[:5]]
    st.write("KeyNote AI uses your practice history to create a targeted passage.")
    st.write("**Current weak letters:** " + (", ".join(top_letters) if top_letters else "Not enough data yet"))
    st.write("**Current weak patterns:** " + (", ".join(top_patterns) if top_patterns else "Not enough data yet"))
    level = st.select_slider("Difficulty", options=["Beginner", "Intermediate", "Advanced"], value="Beginner")
    length = st.select_slider("Passage length", options=["Short", "Medium", "Long"], value="Medium")
    if st.button("✨ Generate my custom lesson", type="primary"):
        with st.spinner("Your AI coach is preparing a lesson..."):
            lesson = generate_custom_lesson(top_letters, top_patterns, level, length)
            lesson_row = {
                "id": str(uuid.uuid4()), "username": username, "title": lesson["title"],
                "tip": lesson["tip"], "passage": lesson["passage"],
                "target_patterns": ", ".join(top_letters + top_patterns),
                "created_at": datetime.now(timezone.utc).isoformat()
            }
            try:
                save_custom(lesson_row)
                st.session_state.active_custom = lesson_row
                st.session_state.practice_source = "custom"
                st.success("Custom lesson generated and saved.")
            except Exception as e:
                st.error(f"Lesson generated, but saving failed: {e}")
            st.session_state.generated_lesson = lesson
    if st.session_state.get("generated_lesson"):
        lesson = st.session_state.generated_lesson
        st.subheader(lesson["title"])
        st.info(lesson["tip"])
        st.code(lesson["passage"])
        def start_custom_practice(lesson):
            st.session_state.active_custom = lesson
            st.session_state.practice_source = "custom"
            st.session_state.practice_completed = False
            st.session_state.practice_text = ""
            st.session_state.selected_lesson = "custom"
            st.session_state.navigation = "Practice"
        
        
        if st.button(
            "Practise this custom lesson",
            type="primary"
        ):
            start_custom_practice(lesson)
            st.rerun()
    st.divider()
    st.subheader("Saved custom lessons")
    for item in custom_lessons:
        with st.expander(item["title"]):
            st.caption(item.get("tip", ""))
            st.write(item["passage"])
            if st.button("Replay", key=f"replay_{item['id']}"):
                start_custom_practice(item)
                st.rerun()

# ---------- History ----------
elif page == "History":
    st.title("📈 Your progress history")
    if not sessions:
        st.info("Your completed sessions will appear here.")
    else:
        df = pd.DataFrame(sessions)
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        df = df.sort_values("created_at")
        c1,c2 = st.columns(2)
        with c1:
            st.subheader("Words per minute")
            st.line_chart(df.set_index("created_at")[["wpm"]])
        with c2:
            st.subheader("Accuracy")
            st.line_chart(df.set_index("created_at")[["accuracy"]])
        st.subheader("Session log")
        view = df[["created_at","lesson_title","wpm","accuracy","errors","duration"]].copy()
        view["created_at"] = view["created_at"].dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(view.sort_values("created_at", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Download my session history (CSV)", df.to_csv(index=False), "keynote_history.csv", "text/csv")
    st.divider()
    with st.expander("Delete my KeyNote AI data"):
        st.warning("This permanently deletes all sessions and custom lessons saved under this profile name.")
        confirm = st.checkbox("I understand and want to delete this profile's data.")
        if st.button("Delete my data", type="secondary", disabled=not confirm):
            delete_user_data(username)
            st.session_state.clear()
            st.success("Your saved data has been deleted.")
            st.rerun()
