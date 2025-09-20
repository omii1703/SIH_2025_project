# HaCkathon/voice.py
import os
import logging
import tempfile
import whisper
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv
from pydub import AudioSegment

# ---------------- Load env ----------------
load_dotenv()
ELEVEN_API_KEY = os.getenv("ELEVEN_API_KEY")

# ---------------- Logger ------------------
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------- Whisper STT ----------------
whisper_model = whisper.load_model("base")  # Options: tiny, base, small, medium, large

# ---------------- ElevenLabs TTS ----------------
tts_client = ElevenLabs(api_key=ELEVEN_API_KEY)

# ---------------- FFmpeg setup for pydub ----------------
AudioSegment.converter = r"C:\Users\om70c\Downloads\ffmpeg-master-latest-win64-gpl\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\Users\om70c\Downloads\ffmpeg-master-latest-win64-gpl\ffmpeg-master-latest-win64-gpl\bin\ffprobe.exe"
logger.info(f"✅ FFmpeg set for pydub:\n ffmpeg={AudioSegment.converter}\n ffprobe={AudioSegment.ffprobe}")

# ---------------- Audio Conversion ----------------
def convert_to_wav(input_path: str) -> str:
    try:
        audio = AudioSegment.from_file(input_path)
        wav_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        audio.export(wav_file.name, format="wav")
        return wav_file.name
    except Exception as e:
        logger.error(f"Audio conversion error: {e}")
        return ""

# ---------------- Speech-to-Text ----------------
def transcribe_audio(audio_path: str) -> str:
    try:
        wav_path = convert_to_wav(audio_path)
        if not wav_path:
            return ""
        result = whisper_model.transcribe(wav_path)
        return result["text"].strip()
    except Exception as e:
        logger.error(f"STT Error (Whisper): {e}")
        return ""

# ---------------- Text-to-Speech ----------------
def synthesize_speech(text: str, output_dir: str = "media") -> str:
    try:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_path = os.path.join(output_dir, f"reply_{next(tempfile._get_candidate_names())}.mp3")

        audio_stream = tts_client.text_to_speech.convert(
            voice_id="Rachel",
            model_id="eleven_multilingual_v2",
            text=text,
            output_format="mp3_44100_128",
        )

        with open(output_path, "wb") as f:
            for chunk in audio_stream:
                f.write(chunk)

        return output_path
    except Exception as e:
        logger.error(f"TTS Error (ElevenLabs): {e}")
        return ""

# ---------------- Full Voice Pipeline ----------------
def process_voice_query(audio_path: str) -> dict:
    try:
        voice_text = transcribe_audio(audio_path)
        if not voice_text:
            return {"error": "Could not transcribe audio."}

        answer_text = f"You said: {voice_text}"
        voice_path = synthesize_speech(answer_text)

        return {
            "query_text": voice_text,
            "answer_text": answer_text,
            "voice_path": voice_path,
        }
    except Exception as e:
        logger.error(f"Voice query failed: {e}")
        return {"error": str(e)}
