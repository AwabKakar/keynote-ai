import os
import re
import json
from collections import Counter
from difflib import SequenceMatcher

LESSONS = [
    {"id":"L01","number":1,"title":"Home Row Basics","goal":"Build muscle memory for the home row and correct finger placement.","targets":"a s d f j k l ;",
     "passages":["asdf jkl; asdf jkl; fjdk sla;","ask a lad; fall; flask; all;","dad asks; a flask falls; all lads ask;"]},
    {"id":"L02","number":2,"title":"Home Row Words","goal":"Type short words using the home row without looking at the keyboard.","targets":"home-row words",
     "passages":["all fall; ask dad; glad; salad;","a lass asks; a flask; a salad;","hall; flask; jag; ask; dad;"]},
    {"id":"L03","number":3,"title":"Top Row","goal":"Reach the top row while keeping your fingers anchored.","targets":"q w e r t y u i o p",
     "passages":["we write; you type; our power;","quiet power; type your report;","were you to write your poetry;"]},
    {"id":"L04","number":4,"title":"Bottom Row","goal":"Practise the bottom row with controlled, accurate movement.","targets":"z x c v b n m , . /",
     "passages":["mix, zoom, cave, box.","can you move, mix, and zoom?","brave men can move; calm minds win."]},
    {"id":"L05","number":5,"title":"Index Finger Reach","goal":"Improve reaches to g, h, t, y, b and n.","targets":"g h t y b n",
     "passages":["the bright night brings hope.","try to bring the right thing.","you have the strength to begin."]},
    {"id":"L06","number":6,"title":"Common Words","goal":"Build rhythm with frequent English words.","targets":"the, be, to, of, and, a, in, that",
     "passages":["the best way to learn is to practise.","we can do more when we work together.","a good habit grows with time and effort."]},
    {"id":"L07","number":7,"title":"Capital Letters and Shift","goal":"Use Shift correctly for sentence starts and names.","targets":"uppercase letters and shift",
     "passages":["Sara and Ali study in London.","My Best Friend Lives Near River Road.","On Friday, Zara Will Visit Islamabad."]},
    {"id":"L08","number":8,"title":"Punctuation","goal":"Practise commas, full stops, colons, quotes and question marks.","targets":". , ; : ' \" ? !",
     "passages":["Wait, read this: are you ready?","She said, \"Try again!\" Then, she smiled.","First: focus. Next, practise; finally, improve!"]},
    {"id":"L09","number":9,"title":"Numbers","goal":"Type number sequences accurately and steadily.","targets":"0 1 2 3 4 5 6 7 8 9",
     "passages":["12345 67890 24680 13579","Room 204 has 3 desks and 12 chairs.","In 2026, practise 15 minutes for 7 days."]},
    {"id":"L10","number":10,"title":"Common Bigrams and Trigrams","goal":"Improve common letter combinations and typing flow.","targets":"th he in er ing ion the",
     "passages":["the thing is that thinking brings strength.","their other idea is improving typing.","the singer is learning interesting information."]},
    {"id":"L11","number":11,"title":"Sentences and Paragraphs","goal":"Maintain accuracy and rhythm across longer text.","targets":"sentence flow and spacing",
     "passages":["Small steps create strong habits. Practise each day and notice your progress.","A calm typist focuses on accuracy first. Speed develops naturally with regular practice.","Learning to type well takes patience, attention, and consistent effort."]},
    {"id":"L12","number":12,"title":"Symbols and Code Snippets","goal":"Practise common programming symbols and punctuation.","targets":"() {} [] = + - _ ; :",
     "passages":["total = price + tax;","def greet(name): return \"Hello, \" + name","items = [1, 2, 3]; result = items[0] + 4"]},
]

def calculate_metrics(target, typed, duration_minutes):
    target = target or ""
    typed = typed or ""
    matcher = SequenceMatcher(None, target, typed, autojunk=False)
    matching = sum(block.size for block in matcher.get_matching_blocks())
    errors = max(len(target), len(typed)) - matching
    accuracy = (matching / max(len(target), len(typed), 1)) * 100
    raw_wpm = (len(typed) / 5) / max(duration_minutes, 1/60)
    wpm = (matching / 5) / max(duration_minutes, 1/60)
    return {
        "wpm": round(wpm, 1), "raw_wpm": round(raw_wpm, 1),
        "accuracy": round(accuracy, 1), "errors": int(errors),
        "duration_seconds": round(duration_minutes * 60, 1)
    }

def analyze_weaknesses(target, typed):
    target, typed = target or "", typed or ""
    matcher = SequenceMatcher(None, target, typed, autojunk=False)
    weak_letters, weak_patterns, confusion = Counter(), Counter(), Counter()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        expected = target[i1:i2]
        actual = typed[j1:j2]
        for char in expected:
            if char.isalnum():
                weak_letters[char.lower()] += 1
        if tag == "replace":
            for exp, got in zip(expected, actual):
                if exp.isalpha() and got.isalpha() and exp.lower() != got.lower():
                    confusion[f"{exp.lower()} → {got.lower()}"] += 1
        # Record target bigrams/trigrams surrounding error positions.
        for pos in range(max(0, i1-1), min(len(target), max(i2, i1+1)+1)):
            for size in (2, 3):
                start = max(0, min(pos, len(target)-size))
                pattern = target[start:start+size].lower()
                if len(pattern) == size and pattern.isalpha():
                    weak_patterns[pattern] += 1
    return {
        "weak_letters": dict(weak_letters.most_common(8)),
        "weak_patterns": dict(weak_patterns.most_common(8)),
        "confusion_pairs": dict(confusion.most_common(8))
    }

def _groq_client():
    try:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        try:
            import streamlit as st
            api_key = st.secrets.get("GROQ_API_KEY", api_key)
        except Exception:
            pass
        if not api_key:
            return None
        return Groq(api_key=api_key, timeout=20.0, max_retries=1)
    except Exception:
        return None

MODEL = "openai/gpt-oss-20b"

def _chat_json(prompt):
    client = _groq_client()
    if not client:
        return None
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role":"system","content":"You are KeyNote AI, a supportive typing coach. Return valid JSON only."},
                {"role":"user","content":prompt}
            ],
            temperature=0.5,
            max_tokens=700,
            response_format={"type":"json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception:
        return None

def build_fallback_lesson(weak_letters, weak_patterns, level, length):
    patterns = list(weak_patterns or []) + list(weak_letters or [])
    patterns = [p for p in patterns if p and p.isalpha()]
    phrase = " ".join(patterns[:5]) if patterns else "the quick brown fox"
    if length == "Short":
        passage = f"The {phrase} practice helps you improve."
    elif length == "Long":
        passage = (f"The {phrase} practice helps you build a steady rhythm. "
                   f"Take your time, focus on accuracy, and repeat the {phrase} patterns. "
                   f"With regular practice, your typing will become more natural.")
    else:
        passage = f"Take your time with {phrase}. Practise the patterns carefully and build a steady rhythm."
    return {
        "title": f"Your {level} Focus Practice",
        "tip": "Start slowly and prioritize accuracy. Increase your speed only when the movement feels comfortable.",
        "passage": passage
    }

def generate_custom_lesson(weak_letters, weak_patterns, level="Beginner", length="Medium"):
    fallback = build_fallback_lesson(weak_letters, weak_patterns, level, length)
    prompt = f"""
Create a typing practice lesson for a QWERTY keyboard learner.
Weak letters: {weak_letters}
Weak patterns: {weak_patterns}
Level: {level}
Length: {length}
Return JSON with exactly these keys: title, tip, passage.
Use natural English, real words and short phrases. Repeat the weak patterns naturally.
Passage length: Short 25-45 words, Medium 50-80 words, Long 90-120 words.
Use ordinary keyboard characters only. Do not include markdown.
"""
    data = _chat_json(prompt)
    if isinstance(data, dict) and all(k in data for k in ("title","tip","passage")):
        passage = str(data["passage"]).strip()
        allowed = re.fullmatch(r"[A-Za-z0-9 .,;:'\"!?()\-\n]+", passage)
        has_target = not (weak_patterns or weak_letters) or any(
            p.lower() in passage.lower() for p in list(weak_patterns or []) + list(weak_letters or [])
        )
        if allowed and len(passage) >= 25 and has_target:
            return {k: str(data[k]).strip() for k in ("title","tip","passage")}
    return fallback

def generate_coaching(metrics, analysis):
    fallback = (
        f"You typed at {metrics['wpm']:.1f} WPM with {metrics['accuracy']:.1f}% accuracy. "
        "Keep a relaxed posture and let your fingers return to the home row. "
        "Practise your most frequent weak letters slowly before trying to increase speed."
    )
    prompt = f"""
Give a concise 3-4 sentence typing coaching summary.
Aggregated metrics only: WPM={metrics['wpm']}, accuracy={metrics['accuracy']}%,
errors={metrics['errors']}. Weak letters={analysis['weak_letters']}.
Weak patterns={analysis['weak_patterns']}. Confusions={analysis['confusion_pairs']}.
Return JSON with one key: feedback. Be encouraging and give one practical tip.
"""
    data = _chat_json(prompt)
    return str(data.get("feedback", fallback)).strip() if isinstance(data, dict) else fallback
