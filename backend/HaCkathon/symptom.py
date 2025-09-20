import os
import re
from dotenv import load_dotenv
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from .db_pdf import get_db_connection

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("❌ GEMINI_API_KEY not found in .env")

genai.configure(api_key=api_key)

# -----------------------------
# Embedding model and chat memory
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chat_history = []

# -----------------------------
# Symptom Agent prompt
# -----------------------------
SYMPTOM_AGENT_PROMPT = """
You are a medical assistant who helps identify possible diseases based on symptoms.
Instructions:
- Only use the information provided in the "Relevant extracts from database".
- Do NOT invent or hallucinate any disease names.
- Give disease names in a bullet list format if multiple possibilities exist.
- If the symptoms do not match any disease in the context, respond with the fallback message.
- Always include the disclaimer at the end:
  "⚠ This is for informational purposes only. Please consult your nearest health center for proper diagnosis and treatment."
"""

FALLBACK_MESSAGE = (
    "I could not find a matching disease. Your query has been recorded for review. "
    "For consultation, you can contact the given helpline number- 1099-12345\n\n"
    "⚠ This is for informational purposes only. Please consult your nearest health center for proper diagnosis and treatment."
)

# -----------------------------
# Helper functions
# -----------------------------
def search_similar_chunks(query: str, top_k: int = 5):
    """Search DB for chunks most similar to the query"""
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

def log_unknown_query(user_q: str):
    """Log unknown symptom queries in PostgreSQL"""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sih.unknown_symptom_queries (
                id SERIAL PRIMARY KEY,
                query_text TEXT,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
        cur.execute(
            "INSERT INTO sih.unknown_symptom_queries (query_text) VALUES (%s)",
            (user_q,)
        )
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ Logged unknown query: {user_q}")
    except Exception as e:
        print("❌ Failed to log unknown query:", e)

# -----------------------------
# Main Symptom Agent function
# -----------------------------
def generate_symptom_answer(user_q: str, top_k: int = 5):

    # 1️⃣ Retrieve relevant context
    retrieved_chunks = search_similar_chunks(user_q, top_k)
    combined_context = "\n\n".join(retrieved_chunks)

    if not retrieved_chunks:
        log_unknown_query(user_q)
        chat_history.append((user_q, FALLBACK_MESSAGE))
        return {"answer": FALLBACK_MESSAGE}

    # 2️⃣ Gemini generation
    recent_history = chat_history[-3:]
    history_text = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in recent_history])
    prompt = f"""
{SYMPTOM_AGENT_PROMPT}

Conversation so far:
{history_text}

Relevant extracts from database:
{combined_context}

User Question:
{user_q}
"""
    try:
        gemini_model = genai.GenerativeModel("gemini-2.0-flash")
        resp = gemini_model.generate_content(
            prompt,
            generation_config={"temperature": 0, "top_p": 1, "max_output_tokens": 500}
        )
        raw_answer = resp.text.strip() if resp and resp.text else FALLBACK_MESSAGE
    except Exception as e:
        print("❌ Gemini error:", e)
        raw_answer = FALLBACK_MESSAGE

    # 3️⃣ Extract disease candidates Gemini suggested
    candidates = re.findall(r"\+\s(.+)", raw_answer)

    # 4️⃣ Keep only diseases that appear in the retrieved context
    filtered = []
    for cand in candidates:
        for chunk in retrieved_chunks:
            if cand.lower() in chunk.lower():
                filtered.append(cand)
                break

    filtered = list(set(filtered))  # remove duplicates

    # 5️⃣ Final answer
    if not filtered:
        log_unknown_query(user_q)
        final_answer = FALLBACK_MESSAGE
    else:
        final_answer = (
            "Based on your symptoms, it could be:\n\n"
            + "\n".join(f"* {d}" for d in filtered)
            + "\n\n⚠ This is for informational purposes only. Please consult your nearest health center for proper diagnosis and treatment."
        )

    chat_history.append((user_q, final_answer))
    return {"answer": final_answer}

# -----------------------------
# CLI REPL for testing
# -----------------------------
if __name__ == "__main__":
    print("🎯 Symptom Agent Started! Enter symptoms in English only.")
    while True:
        q = input("\n👤 You: ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        result = generate_symptom_answer(q)
        print("\n🤖 Assistant:", result["answer"])