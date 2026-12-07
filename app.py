import json
import time

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="JP–KR Bridge", layout="wide")
st.title("JP–KR Bridge")
st.write("เรียนภาษาญี่ปุ่นผ่านภาษาเกาหลี: แปล วิเคราะห์คำศัพท์และไวยากรณ์ และตรวจคำแปลของคุณ")
st.caption("จัดทำโดย: สุวภัทร จิตรมนตรี  รหัสนิสิต 6640266222")

with st.sidebar:
    st.header("ตั้งค่า")
    try:
        api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        api_key = ""
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password")
    model_name = st.selectbox("Model", ["gemini-3.5-flash", "gemini-3.5-flash-lite"],
                              help="flash แม่นกว่า, flash-lite เร็วกว่า ถ้าตัวที่เลือกไม่ว่าง แอปจะลองอีกตัวให้เอง")
    jlpt_level = st.selectbox("ระดับ JLPT ของผู้เรียน", ["N5", "N4", "N3", "N2", "N1"], index=2)
    n_words = st.slider("จำนวนคำศัพท์", 3, 20, 8)

jp_text = st.text_area("ข้อความภาษาญี่ปุ่น", height=150,
                       placeholder="明日の試験のために、図書館で勉強しています。")
my_ko = st.text_area("คำแปลภาษาเกาหลีของคุณ (ไม่บังคับ)", height=100,
                     placeholder="내일 시험을 위해 도서관에서 공부하고 있어요.")

PROMPT = """You are an expert Japanese and Korean language teacher for Thai university students
who already know Korean well and are learning Japanese at about JLPT {level}.
Write every explanation and meaning in THAI.

Analyse the Japanese text below and do ALL of the following steps.

STEP 1 - Translation
Translate the whole text into natural Korean and into natural Thai.

STEP 2 - Vocabulary
Choose the {n} most useful words for a JLPT {level} learner (skip particles and very basic words
unless the text has nothing else). For each word give:
- word: the word as written in the text
- reading: reading in hiragana
- pos: part of speech in Thai (เช่น คำนาม, คำกริยา, คำคุณศัพท์, คำวิเศษณ์)
- meaning_th: meaning in Thai
- korean: the word a Korean speaker would ACTUALLY use (e.g. 去年 → 작년, not 거년)
- hanja_korean: if the word contains kanji, give each kanji with its Sino-Korean reading,
  e.g. "準=준, 備=비"; otherwise "-". If the word uses a native Japanese (kun'yomi) reading,
  still give the Sino-Korean reading but add a COMMON everyday Sino word that uses it,
  e.g. "食=식 (食事 しょくじ = 식사)". Never use rare, vulgar or adult words as examples.
- jlpt: estimated JLPT level (N5-N1)
- note_th: a short note in Thai. Say clearly if the Japanese and Korean words share the same
  hanja and meaning, OR if they are false friends (same hanja but different meaning or usage
  in Korean), OR if the Japanese word is native (kun'yomi) so the Korean equivalent is not
  a hanja word, OR if the usual Korean word uses DIFFERENT hanja (e.g. 去年 vs 작년 = 昨年;
  掃除 vs 청소 = 淸掃) - then write the Korean word's hanja. Otherwise give a memory tip.
  Make sure the note agrees with the "korean" column.
- source_sentence: the sentence from the text where the word appears

STEP 3 - Grammar
List every important grammar pattern in the text. For each give:
- japanese: the pattern, e.g. "〜ている"
- korean: the closest Korean pattern, e.g. "-고 있다"
- meaning_th: meaning in Thai
- jlpt: JLPT level
- difference_th: in Thai, how the Japanese and Korean patterns differ in form or usage
- source: the part of the text that uses it

STEP 4 - Check the learner's Korean translation
Learner's translation: \"\"\"{my_ko}\"\"\"
If it is empty, return "score": null, "corrections": [] and "alternatives": [].
Otherwise compare it with the Japanese text and check it STRICTLY, like a professional
translation teacher. Check accuracy, grammar, particles, word choice, politeness level,
and how natural it sounds to a native Korean speaker. Give:
- score: integer 0-10. Give 10 only if a native translator would not change anything.
- overall_th: one or two sentences of overall feedback in Thai
- corrections: a list of problems, each with (even if the translation is correct, include at
  least one item with type "สำนวน" that shows a more natural or more varied way to say it)
  original (the learner's words), suggestion (better Korean),
  type (one of: คำศัพท์, ไวยากรณ์, ระดับภาษา, ความหมายตกหล่น, สำนวน),
  explanation_th (why, in Thai; compare with the Japanese when helpful)
- alternatives: two full alternative translations, one with level "존댓말 (สุภาพ)" and
  one with level "반말 (กันเอง)". They MUST be worded differently from the learner's translation
  (use different vocabulary or structure) so the learner sees new ways to say it.

Rules: never leave a field empty. Write Korean grammar forms without a space after "-"
(e.g. "-덕분에" not "- 덕분에").

Return ONLY valid JSON with exactly this shape:
{{
  "translation": {{"korean": "...", "thai": "..."}},
  "vocabulary": [{{"word": "", "reading": "", "pos": "", "meaning_th": "", "korean": "",
                  "hanja_korean": "", "jlpt": "", "note_th": "", "source_sentence": ""}}],
  "grammar": [{{"japanese": "", "korean": "", "meaning_th": "", "jlpt": "",
               "difference_th": "", "source": ""}}],
  "feedback": {{"score": 0, "overall_th": "", "corrections": [{{"original": "", "suggestion": "",
               "type": "", "explanation_th": ""}}],
               "alternatives": [{{"level": "", "text": ""}}]}}
}}

Japanese text:
\"\"\"{jp_text}\"\"\"
"""

VOCAB_COLS = {
    "word": "คำศัพท์", "reading": "คำอ่าน", "pos": "ชนิดคำ", "meaning_th": "ความหมาย",
    "korean": "คำเกาหลี", "hanja_korean": "ฮันจา-เสียงเกาหลี", "jlpt": "JLPT",
    "note_th": "ข้อสังเกต", "source_sentence": "ประโยคจากต้นฉบับ",
}
GRAMMAR_COLS = {
    "japanese": "ไวยากรณ์ญี่ปุ่น", "korean": "รูปเกาหลีที่เทียบกัน", "meaning_th": "ความหมาย",
    "jlpt": "JLPT", "difference_th": "ความต่างระหว่างสองภาษา", "source": "จากต้นฉบับ",
}
CORRECTION_COLS = {
    "original": "ส่วนที่แปล", "suggestion": "ที่แนะนำ", "type": "ประเภท",
    "explanation_th": "คำอธิบาย",
}
ALT_COLS = {"level": "ระดับภาษา", "text": "คำแปลทางเลือก"}


def call_gemini(text, my_translation):
    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
    prompt = PROMPT.format(level=jlpt_level, n=n_words, my_ko=my_translation, jp_text=text)
    models = [model_name] + [m for m in ["gemini-3.5-flash", "gemini-3.5-flash-lite"] if m != model_name]
    last_error = None
    for model in models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json",
                                                       temperature=0.3),
                )
                return json.loads(resp.text), model
            except Exception as e:
                last_error = e
                busy = any(code in str(e) for code in ["503", "429", "500", "UNAVAILABLE"])
                if not busy:
                    break
                time.sleep(2 * (attempt + 1))
    raise last_error


def make_table(rows, cols):
    df = pd.DataFrame(rows or [])
    df = df.reindex(columns=list(cols.keys())).fillna("")
    df = df.rename(columns=cols)
    df.index = range(1, len(df) + 1)
    return df


def show_table(df, filename, key):
    if df.empty:
        st.info("ไม่มีข้อมูลในส่วนนี้")
        return
    shown = df.map(lambda v: "\u200b" + v if isinstance(v, str) and v[:1] in "-*+" else v)
    st.table(shown)
    st.download_button("ดาวน์โหลด CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=key)


if st.button("วิเคราะห์", type="primary"):
    if not api_key:
        st.error("ยังไม่ได้ใส่ API key")
    elif not jp_text.strip():
        st.warning("กรุณาใส่ข้อความภาษาญี่ปุ่นก่อน")
    else:
        with st.spinner("Gemini กำลังวิเคราะห์..."):
            try:
                result, used_model = call_gemini(jp_text, my_ko.strip())
                st.session_state["result"] = result
                st.session_state["has_ko"] = bool(my_ko.strip())
                if used_model != model_name:
                    st.info(f"{model_name} ไม่ว่าง จึงใช้ {used_model} แทน")
            except Exception as e:
                st.session_state.pop("result", None)
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    st.error("ตอนนี้ Gemini มีคนใช้เยอะ ลองกดวิเคราะห์อีกครั้งในอีกสักครู่")
                else:
                    st.error(f"เกิดข้อผิดพลาด: {e}")

if "result" in st.session_state:
    result = st.session_state["result"]
    tab_names = ["คำแปล", "คำศัพท์", "ไวยากรณ์"]
    if st.session_state.get("has_ko"):
        tab_names.append("ตรวจคำแปล")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        tr = result.get("translation", {})
        st.subheader("ภาษาเกาหลี")
        st.info(tr.get("korean", ""))
        st.subheader("ภาษาไทย")
        st.info(tr.get("thai", ""))

    with tabs[1]:
        show_table(make_table(result.get("vocabulary"), VOCAB_COLS), "vocabulary.csv", "dl_vocab")

    with tabs[2]:
        show_table(make_table(result.get("grammar"), GRAMMAR_COLS), "grammar.csv", "dl_grammar")

    if st.session_state.get("has_ko"):
        with tabs[3]:
            fb = result.get("feedback", {}) or {}
            score = fb.get("score")
            st.metric("คะแนน", f"{score}/10" if score is not None else "-")
            if fb.get("overall_th"):
                st.write(fb["overall_th"])
            st.subheader("จุดที่ควรแก้")
            corrections = make_table(fb.get("corrections"), CORRECTION_COLS)
            if corrections.empty:
                st.success("ไม่พบจุดที่ต้องแก้ คำแปลดีมาก")
            else:
                show_table(corrections, "corrections.csv", "dl_corr")
            st.subheader("คำแปลทางเลือก")
            show_table(make_table(fb.get("alternatives"), ALT_COLS), "alternatives.csv", "dl_alt")
