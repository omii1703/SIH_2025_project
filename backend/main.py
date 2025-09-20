from fastapi import FastAPI, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import psycopg2, os, logging, requests, tempfile
from dotenv import load_dotenv
from twilio.rest import Client
from HaCkathon.qna import generate_answer  # ✅ text agent
from HaCkathon.voice import process_voice_query  # ✅ voice agent
from HaCkathon.symptom import generate_symptom_answer  # ✅ symptom agent

# ------------------- Load environment variables -------------------
load_dotenv()
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER")
BASE_URL = os.getenv("BASE_URL")  # e.g., https://abcd.ngrok.io

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
}

# ------------------- Twilio client -------------------
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

# ------------------- FastAPI setup -------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve temporary audio files
if not os.path.exists("media"):
    os.makedirs("media")
app.mount("/media", StaticFiles(directory="media"), name="media")

# ------------------- Logger -------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------- Phone Number Normalization -------------------
def normalize_number(num: str) -> str:
    """Ensure phone number is always in +E.164 format (e.g., +919876543210)."""
    num = num.replace("whatsapp:", "").strip()
    if not num.startswith("+"):
        num = f"+{num}"
    return num

# ------------------- Helper Functions -------------------
def get_users_by_area(area: str):
    try:
        with psycopg2.connect(**DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT phone_number FROM sih.users WHERE LOWER(region)=LOWER(%s);",
                    (area,),
                )
                return [normalize_number(row[0]) for row in cur.fetchall()]
    except Exception as e:
        logger.error(f"DB error: {e}")
        return []


def send_whatsapp_message(to_number: str, message: str):
    try:
        to_number = normalize_number(to_number)
        msg = twilio_client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER, body=message, to=f"whatsapp:{to_number}"
        )
        logger.info(f"Sent to {to_number}, SID: {msg.sid}")
        return True
    except Exception as e:
        logger.error(f"Error sending to {to_number}: {e}")
        return False


# ------------------- Dummy Gov Website -------------------
def send_alert_to_government_portal(alert: str):
    logger.info("⚠️ Alert also sent to Government Health Portal!")
    logger.info(f"[Gov Portal Payload] {alert}")
    try:
        resp = requests.post(
            "https://data.gov.in/apis/8e42525f-53e8-4ffc-8501-e8f7ec12a649",
            json={"alert": alert},
            timeout=5,
        )
        logger.info(f"[Gov Portal API] Response code: {resp.status_code}")
    except Exception as e:
        logger.warning(f"[Gov Portal API] Failed to send : {e}")
    return True


# ------------------- Vaccination Workflow -------------------
VACCINATION_QUESTIONS = [
    "Please provide the full name of the patient.",
    "Please provide the patient's age.",
    "Do you have any allergies? (Yes/No)",
    "Preferred doctor (if any)?",
]

# Track conversation state per user
user_vaccination_state = {}  # {phone_number: {"step": int, "answers": [], "info": dict}}


def start_vaccination_workflow(user_number: str, vaccination_info: dict):
    user_number = normalize_number(user_number)
    user_vaccination_state[user_number] = {"step": 0, "answers": [], "info": vaccination_info}
    intro = (
        f"📢 Vaccination Notification!\n"
        f"Disease: {vaccination_info['disease_name']}\n"
        f"Age-group: {vaccination_info['age_group']}\n"
        f"Date: {vaccination_info['date']}\n"
        f"Time: {vaccination_info['time']}\n"
        f"Area: {vaccination_info['area']}\n\n"
        f"Let's start your vaccination booking."
    )
    send_whatsapp_message(user_number, intro)
    send_whatsapp_message(user_number, VACCINATION_QUESTIONS[0])


def handle_vaccination_reply(user_number: str, user_message: str):
    user_number = normalize_number(user_number)
    state = user_vaccination_state.get(user_number)
    if not state:
        return False  # no vaccination in progress

    step = state["step"]
    state["answers"].append(user_message)
    state["step"] += 1

    if state["step"] < len(VACCINATION_QUESTIONS):
        next_q = VACCINATION_QUESTIONS[state["step"]]
        send_whatsapp_message(user_number, next_q)
    else:
        # Completed
        send_whatsapp_message(
            user_number,
            "✅ Your vaccination booking is successfully completed!\n\n"
            f"Summary:\n"
            f"Name: {state['answers'][0]}\n"
            f"Age: {state['answers'][1]}\n"
            f"Allergies: {state['answers'][2]}\n"
            f"Doctor: {state['answers'][3]}",
        )
        user_vaccination_state.pop(user_number, None)
    return True


# ------------------- API Routes -------------------
@app.get("/")
async def root():
    return {"message": "FastAPI backend running ✅"}


@app.post("/send-alert")
async def send_alert(
    disease_name: str = Form(...),
    area_affected: str = Form(...),
    symptoms: str = Form(...),
    preventions: str = Form(...),
):
    alert = (
        f"📢 Disease Outbreak Alert!\n\n"
        f"Disease: {disease_name}\n"
        f"Area: {area_affected}\n"
        f"Symptoms: {symptoms}\n"
        f"Prevention: {preventions}"
    )
    users = get_users_by_area(area_affected)
    sent_count = sum([send_whatsapp_message(u, alert) for u in users])
    send_alert_to_government_portal(alert)
    return {
        "status": "success",
        "message": f"Outbreak alert sent to {sent_count} users and forwarded to government portal ✅",
    }


@app.post("/book-vaccination")
async def book_vaccination(request: Request):
    data = await request.json()
    users = get_users_by_area(data.get("area", ""))
    for u in users:
        start_vaccination_workflow(u, data)
    return {
        "status": "success",
        "message": f"Vaccination workflow started for {len(users)} users",
    }


# ------------------- WhatsApp Chatbot -------------------
@app.post("/whatsapp-webhook")
async def whatsapp_webhook(request: Request):
    form = await request.form()
    user_number = normalize_number(form.get("From", ""))
    user_message = form.get("Body", "").strip()
    num_media = int(form.get("NumMedia", 0))

    # Ignore bot's own messages
    if user_number == normalize_number(TWILIO_WHATSAPP_NUMBER):
        return {"status": "ignored", "reason": "Own message"}

    logger.info(
        f"📩 Incoming message from {user_number}: {user_message}, NumMedia={num_media}"
    )

    # ------------------ Handle Voice Input ------------------
    if num_media > 0:
        media_url = form.get("MediaUrl0")
        media_content_type = form.get("MediaContentType0", "")
        if media_content_type.startswith("audio"):
            try:
                # ✅ Download audio from Twilio with authentication
                resp = requests.get(
                    media_url, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                )
                if resp.status_code != 200:
                    logger.error(
                        f"Download error: {resp.status_code} for url: {media_url}"
                    )
                    send_whatsapp_message(
                        user_number, "⚠️ Could not download your voice message."
                    )
                    return {
                        "status": "error",
                        "reason": f"Download failed: {resp.status_code}",
                    }

                tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".ogg")
                tmp_file.write(resp.content)
                tmp_file.flush()
                tmp_file.close()

                agent_result = process_voice_query(tmp_file.name)
                if not agent_result or "error" in agent_result:
                    send_whatsapp_message(
                        user_number,
                        f"⚠️ {agent_result.get('error', 'Voice processing failed.')}",
                    )
                    return {"status": "error", "reason": "Voice processing failed"}

                agent_text = agent_result.get("answer_text", "")
                tts_file_path = agent_result.get("voice_path", "")

                if BASE_URL and tts_file_path:
                    media_url_whatsapp = f"{BASE_URL}/{tts_file_path.replace(os.sep, '/')}"
                    twilio_client.messages.create(
                        from_=f"whatsapp:{TWILIO_WHATSAPP_NUMBER}",
                        to=f"whatsapp:{user_number}",
                        media_url=[media_url_whatsapp],
                    )
                else:
                    send_whatsapp_message(user_number, agent_text)

                return {"status": "success", "reply": agent_text}

            except Exception as e:
                logger.error(f"❌ Error handling voice message: {e}")
                send_whatsapp_message(
                    user_number, "⚠️ Sorry, I could not process your voice message."
                )
                return {"status": "error", "reason": str(e)}

    # ------------------ Handle Vaccination Replies ------------------
    if user_number in user_vaccination_state:
        handled = handle_vaccination_reply(user_number, user_message)
        if handled:
            return {"status": "success", "reply": "Vaccination workflow updated"}

    # ------------------ Handle Text Input ------------------
    if user_message:
        try:
            # 🔍 Detect symptom-related queries
            symptom_keywords = ["fever", "cough", "headache", "pain", "vomit", "sore", "rash", "chills"]
            if any(word in user_message.lower() for word in symptom_keywords):
                logger.info("🩺 Detected possible symptoms → using Symptom Agent")
                agent_response = generate_symptom_answer(user_message)["answer"]
            else:
                logger.info("💬 Using general QnA agent")
                agent_response = generate_answer(user_message)["answer"]

            if len(agent_response) > 1500:
                agent_response = agent_response[:1500] + "... (truncated)"
            send_whatsapp_message(user_number, agent_response)
        except Exception as e:
            logger.error(f"❌ Failed to generate/send agent response: {e}")
            send_whatsapp_message(
                user_number, "⚠️ Sorry, I could not process your message."
            )
            agent_response = "⚠️ Error"
        return {"status": "success", "reply": agent_response}

    return {"status": "ignored", "reason": "Empty message or unsupported media"}
