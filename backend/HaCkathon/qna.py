import os
import re
import time
import tempfile
import pygame
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from .db_pdf import get_db_connection
from langdetect import detect
from deep_translator import GoogleTranslator
import speech_recognition as sr
from gtts import gTTS

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env")
genai.configure(api_key=api_key)

# -----------------------------
# Embedding and chat memory
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chat_history = []
conversation_lang = "en"

MEDICAL_SYSTEM_PROMPT = """
You are a friendly medical assistant.
- Always keep answers short and WhatsApp-friendly.
- Use simple, human-readable language.
- If user asks about a disease, start with a short definition.
- Ask what they want to know next (symptoms, treatment, prevention, etc.).
- If unsure, say "I don't know" instead of making up.
- Always reply in the same language as the user.
"""

# -----------------------------
# Speech recognition
# -----------------------------
recognizer = sr.Recognizer()

def listen_audio(timeout=5, phrase_time_limit=12) -> str | None:
    """Listen from microphone and return recognized text."""
    try:
        with sr.Microphone() as source:
            print(f"🎤 Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
    except sr.WaitTimeoutError:
        print("⏱ No speech detected.")
        return None
    try:
        text = recognizer.recognize_google(audio)
        print("📝 Recognized:", text)
        return text
    except sr.UnknownValueError:
        print("❌ Could not understand audio.")
        return None
    except sr.RequestError as e:
        print("❌ Speech recognition error:", e)
        return None

# -----------------------------
# Text-to-Speech
# -----------------------------
def speak_gtts(text: str, lang_code: str = "en") -> bool:
    """Convert text to speech and play via pygame."""
    try_codes = [lang_code, "en"]
    last_exc = None
    for code in try_codes:
        try:
            tts = gTTS(text=text, lang=code)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                tmp_path = fp.name
                tts.save(tmp_path)

            pygame.mixer.init()
            pygame.mixer.music.load(tmp_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.quit()
            os.remove(tmp_path)
            return True
        except Exception as e:
            last_exc = e
            continue
    print("❌ TTS failed:", last_exc)
    return False

# -----------------------------
# Helpers
# -----------------------------
def extract_main_topic(user_q: str) -> str:
    match = re.findall(r'\b([A-Z][a-z]+(?: [A-Z][a-z]+)*)\b', user_q)
    if match:
        return match[0]
    for word in user_q.split():
        if len(word) > 3:
            return word
    return None

def search_similar_chunks(query: str, top_k: int = 5):
    """Search DB for similar PDF chunks using embeddings."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        query_emb = embed_model.encode(query).tolist()
        cur.execute("""
            SELECT chunk_text
            FROM sih.medicine_pdf
            ORDER BY embedding <-> %s::vector
            LIMIT %s;
        """, (str(query_emb), top_k))
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [r[0] for r in rows]
    except Exception as e:
        print("❌ DB search error:", e)
        return []

# -----------------------------
# Generate answer
# -----------------------------
def generate_answer(user_q: str, top_k: int = 5, input_type: str = "text"):
    """
    input_type: "text" -> return text
                "voice" -> return voice output
    """
    global conversation_lang

    # 1️⃣ Detect language
    try:
        detected_lang = detect(user_q)
    except:
        detected_lang = "en"
    if any("\u0B00" <= c <= "\u0B7F" for c in user_q):  # Odia
        detected_lang = "or"
    conversation_lang = detected_lang

    # 2️⃣ Translate to English for DB search
    try:
        if detected_lang in ["hi", "or"]:
            query_for_search = GoogleTranslator(source='auto', target='en').translate(user_q)
        else:
            query_for_search = user_q
    except:
        query_for_search = user_q

    # 3️⃣ Retrieve context
    retrieved_chunks = search_similar_chunks(query_for_search, top_k)
    combined_context = "\n\n".join(retrieved_chunks)

    # 4️⃣ Conversation history
    recent_history = chat_history[-3:]
    history_text = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in recent_history])

    # 5️⃣ Prepare Gemini prompt
    prompt = f"""
{MEDICAL_SYSTEM_PROMPT}

Conversation so far:
{history_text}

Relevant extracts from database:
{combined_context}

User Question (in {detected_lang.upper()}):
{user_q}

⚠️ Respond in the same language as the user.
"""

    # 6️⃣ Generate answer
    try:
        gemini_model = genai.GenerativeModel("gemini-2.0-flash")
        resp = gemini_model.generate_content(
            prompt,
            generation_config={"temperature": 0.3, "top_p": 0.9, "max_output_tokens": 300}
        )
        answer = resp.text.strip() if resp and hasattr(resp, "text") else "⚠️ No answer generated."
    except Exception as e:
        print("❌ Gemini error:", e)
        answer = "⚠️ Sorry, I could not process your question."

    # Trim for WhatsApp
    if len(answer) > 1500:
        answer = answer[:1500] + "... (truncated)"

    # Update history
    chat_history.append((user_q, answer))

    # 7️⃣ Return based on input type
    if input_type == "voice":
        speak_gtts(answer, lang_code=conversation_lang)
        return None
    else:
        return {"answer": answer}

# -----------------------------
# Unified entry points
# -----------------------------
def handle_text_query(user_q: str):
    """Return text response for a text query."""
    return generate_answer(user_q, input_type="text")["answer"]

def handle_voice_query():
    """Listen from mic, generate and speak voice response."""
    spoken_text = listen_audio()
    if not spoken_text:
        print("❌ Could not capture your voice.")
        return
    generate_answer(spoken_text, input_type="voice")

# -----------------------------
# Example usage (for CLI testing)
# -----------------------------
if __name__ == "__main__":
    print("🎯 Medical Assistant Started! Speak or type your query.")

    while True:
        try:
            user_input = input()  # in real use, this is incoming text
        except EOFError:
            break

        if not user_input:
            # No text → assume voice
            handle_voice_query()
        else:
            answer = handle_text_query(user_input)
            print("🤖 Assistant:", answer)
