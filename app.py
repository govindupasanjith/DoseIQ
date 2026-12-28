import io
import json
import os
import sqlite3
import time
from datetime import datetime

import cv2
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from gtts import gTTS
from PIL import Image

load_dotenv()

DB_PATH = "reminders.db"

st.set_page_config(
    page_title="Sinhala Prescription Explainer",
    page_icon="💊",
    layout="wide",
)


# ---------------- Database Helpers ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            medicine_name TEXT NOT NULL,
            dosage TEXT,
            meal_timing TEXT,
            reminder_time TEXT NOT NULL,
            channel TEXT DEFAULT 'Web',
            telegram_chat_id TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_reminders(items: list[dict]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    now = datetime.now().isoformat(timespec="seconds")
    for item in items:
        cur.execute(
            """
            INSERT INTO reminders
            (medicine_name, dosage, meal_timing, reminder_time, channel, telegram_chat_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item["medicine_name"],
                item["dosage"],
                item["meal_timing"],
                item["reminder_time"],
                item["channel"],
                item.get("telegram_chat_id", ""),
                now,
            ),
        )
    conn.commit()
    conn.close()


def fetch_reminders():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, medicine_name, dosage, meal_timing, reminder_time, channel, created_at
        FROM reminders
        ORDER BY id DESC
        """
    )
    rows = cur.fetchall()
    conn.close()
    return rows


# ---------------- Image Preprocessing ----------------
def preprocess_prescription(pil_img: Image.Image, contrast: float = 1.3, denoise: bool = True) -> Image.Image:
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # CLAHE for uneven lighting on handwritten prescriptions
    clahe = cv2.createCLAHE(clipLimit=max(1.0, contrast), tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    if denoise:
        enhanced = cv2.fastNlMeansDenoising(enhanced, h=10, templateWindowSize=7, searchWindowSize=21)

    # Resize if overly huge for faster upload
    h, w = enhanced.shape
    max_side = 1600
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        enhanced = cv2.resize(enhanced, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    return Image.fromarray(enhanced)


# ---------------- Gemini Vision + Sinhala Structuring ----------------
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_readable": {"type": "BOOLEAN"},
        "readability_note_si": {"type": "STRING"},
        "medicines": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "dosage": {"type": "STRING"},
                    "frequency_code": {"type": "STRING"},
                    "frequency_si": {"type": "STRING"},
                    "meal_timing_si": {"type": "STRING"},
                    "purpose_si": {"type": "STRING"},
                    "how_to_take_si": {"type": "STRING"},
                    "side_effects_si": {"type": "STRING"},
                    "warnings_si": {"type": "STRING"},
                    "suggested_times": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                },
                "required": [
                    "name",
                    "dosage",
                    "frequency_code",
                    "frequency_si",
                    "meal_timing_si",
                    "purpose_si",
                    "how_to_take_si",
                    "side_effects_si",
                    "warnings_si",
                    "suggested_times",
                ],
            },
        },
    },
    "required": ["is_readable", "readability_note_si", "medicines"],
}


def analyze_prescription(api_key: str, img: Image.Image) -> dict:
    client = genai.Client(api_key=api_key)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    img_bytes = buf.getvalue()

    prompt = """
You are a careful medical information assistant helping Sri Lankan patients understand prescriptions in simple Sinhala.
Examine this prescription image and extract each medicine.
Expand abbreviations like OD (once daily), BD (twice daily), TDS (three times daily), QID (four times daily), Nocte (at night), PRN (as needed).
Suggest practical 24-hour HH:MM reminder times (e.g. ["08:00", "20:00"] for BD).
If handwriting is too blurry or uncertain, set is_readable=false and explain in readability_note_si.
Keep Sinhala clear, respectful, and easy for older adults to understand. Do not diagnose or replace a doctor.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.2,
        ),
    )
    return json.loads(response.text)


# ---------------- Sinhala TTS ----------------
def text_to_sinhala_mp3(text: str) -> bytes:
    tts = gTTS(text=text, lang="si")
    out = io.BytesIO()
    tts.write_to_fp(out)
    out.seek(0)
    return out.read()


# ---------------- Telegram Reminder ----------------
def send_telegram_message(bot_token: str, chat_id: str, message: str) -> tuple[bool, str]:
    if not bot_token or not chat_id:
        return False, "Telegram Bot Token හෝ Chat ID ඇතුළත් කර නැත."
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        res = requests.post(
            url,
            json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=15,
        )
        data = res.json()
        if res.status_code == 200 and data.get("ok"):
            return True, "Telegram reminder එක සාර්ථකව යැවුණා!"
        return False, f"Telegram error: {data.get('description', res.text)}"
    except Exception as exc:
        return False, f"Request failed: {exc}"


# ---------------- UI ----------------
init_db()

st.title("💊 Sinhala Prescription & Medicine Explainer")
st.caption("AI Vision + Simple Sinhala Cards + Voice Audio + Smart Reminder Alerts")

st.warning(
    "⚠️ **Medical Disclaimer:** මෙම app එකෙන් ලබා දෙන විස්තර වෛද්‍ය උපදෙස් හෝ රෝග විනිශ්චයක් නොවේ. "
    "බෙහෙත් ගැනීමට පෙර සැකයක් ඇත්නම් වෛද්‍යවරයෙකු හෝ pharmacist කෙනෙකුගෙන් තහවුරු කරගන්න."
)

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Loaded from .env if present",
    )
    contrast = st.slider("Image Contrast (CLAHE)", 1.0, 3.0, 1.5, 0.1)
    denoise = st.checkbox("Noise Reduction", value=True)

    st.divider()
    st.subheader("📲 Telegram Reminder Config")
    tg_token = st.text_input("Bot Token", value=os.getenv("TELEGRAM_BOT_TOKEN", ""), type="password")
    tg_chat_id = st.text_input("Chat ID", value=os.getenv("TELEGRAM_CHAT_ID", ""))

tab_scan, tab_saved = st.tabs(["📷 Scan & Explain", "⏰ Saved Reminders"])

with tab_scan:
    uploaded = st.file_uploader(
        "Prescription photo එක upload කරන්න (JPG / PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded:
        raw_img = Image.open(uploaded)
        processed_img = preprocess_prescription(raw_img, contrast=contrast, denoise=denoise)

        col1, col2 = st.columns(2)
        with col1:
            st.image(raw_img, caption="Original Prescription", use_container_width=True)
        with col2:
            st.image(processed_img, caption="Preprocessed Image", use_container_width=True)

        if st.button("🔍 Analyze Prescription", type="primary"):
            if not api_key:
                st.error("කරුණාකර Gemini API Key එක ඇතුළත් කරන්න.")
            else:
                with st.spinner("Prescription එක කියවමින් සිංහල විස්තර සකසමින්..."):
                    try:
                        result = analyze_prescription(api_key, processed_img)
                        st.session_state["analysis_result"] = result
                    except Exception as e:
                        st.error(f"Analysis failed: {e}")

    result = st.session_state.get("analysis_result")
    if result:
        if not result.get("is_readable", True):
            st.error(f"අකුරු පැහැදිලි මදි: {result.get('readability_note_si', '')}")

        medicines = result.get("medicines", [])
        if not medicines:
            st.info("බෙහෙත් නම් හඳුනාගත නොහැකි විය. වඩාත් පැහැදිලි photo එකක් උත්සාහ කරන්න.")
        else:
            st.subheader(f"📋 හඳුනාගත් බෙහෙත් ({len(medicines)})")
            reminders_to_save = []

            for idx, med in enumerate(medicines):
                with st.container(border=True):
                    st.markdown(f"### {idx + 1}. {med['name']}  `{med['frequency_code']}`")
                    c1, c2, c3 = st.columns(3)
                    c1.write(f"**මාත්‍රාව:** {med['dosage']}")
                    c2.write(f"**වාර ගණන:** {med['frequency_si']}")
                    c3.write(f"**කෑමට සාපේක්ෂව:** {med['meal_timing_si']}")

                    st.write(f"**භාවිතය:** {med['purpose_si']}")
                    st.write(f"**ගන්නා ක්‍රමය:** {med['how_to_take_si']}")
                    st.write(f"**සාමාන්‍ය අතුරු ආබාධ:** {med['side_effects_si']}")
                    st.write(f"**අවධානය යොමු කළ යුතු කරුණු:** {med['warnings_si']}")

                    voice_text = (
                        f"බෙහෙතේ නම {med['name']}. "
                        f"මාත්‍රාව {med['dosage']}. "
                        f"{med['frequency_si']}. "
                        f"{med['meal_timing_si']}. "
                        f"භාවිතය: {med['purpose_si']}. "
                        f"අවවාදය: {med['warnings_si']}."
                    )

                    if st.button(f"🔊 Sinhala Voice Play", key=f"tts_{idx}"):
                        with st.spinner("Audio generate කරමින්..."):
                            mp3_bytes = text_to_sinhala_mp3(voice_text)
                            st.audio(mp3_bytes, format="audio/mp3")

                    suggested = med.get("suggested_times") or ["08:00"]
                    chosen_times = st.multiselect(
                        "Reminder Times (24h)",
                        options=["06:00", "07:00", "08:00", "12:00", "13:00", "14:00", "18:00", "19:00", "20:00", "21:00", "22:00"],
                        default=[t for t in suggested if t in ["06:00", "07:00", "08:00", "12:00", "13:00", "14:00", "18:00", "19:00", "20:00", "21:00", "22:00"]] or ["08:00"],
                        key=f"times_{idx}",
                    )
                    channel = st.selectbox("Channel", ["Telegram", "Web"], key=f"ch_{idx}")

                    for t in chosen_times:
                        reminders_to_save.append(
                            {
                                "medicine_name": med["name"],
                                "dosage": med["dosage"],
                                "meal_timing": med["meal_timing_si"],
                                "reminder_time": t,
                                "channel": channel,
                                "telegram_chat_id": tg_chat_id,
                            }
                        )

                    if st.button(f"📲 Send Test Telegram Reminder Now", key=f"tg_test_{idx}"):
                        msg = (
                            f"💊 <b>මතක් කිරීමයි</b>\n"
                            f"බෙහෙත: <b>{med['name']}</b>\n"
                            f"මාත්‍රාව: {med['dosage']}\n"
                            f"උපදෙස්: {med['meal_timing_si']}"
                        )
                        ok, info = send_telegram_message(tg_token, tg_chat_id, msg)
                        (st.success if ok else st.error)(info)

            if reminders_to_save and st.button("💾 Save All Reminders to Schedule", type="primary"):
                save_reminders(reminders_to_save)
                st.success(f"{len(reminders_to_save)} reminders save කරන ලදී!")

with tab_saved:
    rows = fetch_reminders()
    if not rows:
        st.info("තවම reminders save කරලා නැහැ.")
    else:
        st.dataframe(
            [
                {
                    "ID": r[0],
                    "Medicine": r[1],
                    "Dosage": r[2],
                    "Meal Timing": r[3],
                    "Time": r[4],
                    "Channel": r[5],
                    "Saved At": r[6],
                }
                for r in rows
            ],
            use_container_width=True,
        )
