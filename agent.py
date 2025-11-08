from __future__ import annotations

import asyncio
import datetime
import os
import stat
import time
from typing import Any, Dict

import httpx
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, RunContext, function_tool
from livekit.plugins import silero, google, groq

# ──────────────────────────────────────────────────────────────────────────────
# Env & defaults
# ──────────────────────────────────────────────────────────────────────────────
load_dotenv()
load_dotenv(".env.local")

# ──────────────────────────────────────────────────────────────────────────────
# Support GOOGLE_APPLICATION_CREDENTIALS via file, raw JSON, or base64 JSON
# ──────────────────────────────────────────────────────────────────────────────
cred_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
cred_json = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
cred_b64  = os.getenv("GOOGLE_APPLICATION_CREDENTIALS_B64")
if not cred_path and (cred_json or cred_b64):
    try:
        if cred_b64 and not cred_json:
            import base64
            cred_json = base64.b64decode(cred_b64).decode("utf-8")
        tmp_path = "/tmp/gcp_sa.json"
        with open(tmp_path, "w") as f:
            f.write(cred_json)
        # restrict permissions
        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)  # 0o600
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = tmp_path
    except Exception as e:
        raise RuntimeError(f"Failed to materialize GOOGLE_APPLICATION_CREDENTIALS from env: {e}")

# Debug: show which auth route is active
_route = ("PATH" if os.getenv("GOOGLE_APPLICATION_CREDENTIALS") else
          "B64"  if os.getenv("GOOGLE_APPLICATION_CREDENTIALS_B64") else
          "JSON" if os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON") else
          "NONE")
print(f"[Google TTS Auth] route={_route} project={os.getenv('GOOGLE_CLOUD_PROJECT')} region={os.getenv('GOOGLE_CLOUD_REGION')}")

# ──────────────────────────────────────────────────────────────────────────────
# US-CENTRAL1 Configuration - Optimal for Google/Groq/LiveKit
# ──────────────────────────────────────────────────────────────────────────────

N8N_WEBHOOK_URL = os.getenv(
    "N8N_WEBHOOK_URL",
    "https://venu171.app.n8n.cloud/webhook/Call-agent-livekit",
)

# Google Cloud / Vertex AI Configuration - US-CENTRAL1 ONLY
GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "learned-digit-477210-a3")
GOOGLE_CLOUD_REGION = os.getenv("GOOGLE_CLOUD_REGION", "us-central1")  # ⚡ Iowa datacenter

# Gemini Configuration - US-CENTRAL1
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TTS_MODEL = os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
GEMINI_TTS_REGION = os.getenv("GEMINI_TTS_REGION", "us-central1")  # ⚡ Changed from 'global'
GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Kore")

# For US audience, you might want to use American English voice instead
# GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Aoede")  # US English female
# GEMINI_TTS_VOICE = os.getenv("GEMINI_TTS_VOICE", "Charon")  # US English male

GEMINI_TTS_STYLE = os.getenv(
    "GEMINI_TTS_STYLE", 
    "Speak naturally in clear American English with a neutral accent. "
    "Use conversational tone with smooth pacing and natural pauses. "
    "Sound professional yet friendly, like a helpful support agent."
)

# STT Configuration - Groq Whisper (US datacenters)
STT_PROVIDER = os.getenv("STT_PROVIDER", "whisper")  # Groq has US-based inference


# ──────────────────────────────────────────────────────────────────────────────
# Enhanced BotCampus AI Support Agent
# ──────────────────────────────────────────────────────────────────────────────
class BotCampusSupportAgent(Agent):
    def __init__(self, company_name: str = "BotCampus AI", current_datetime: str = "", day_name: str = "") -> None:
        self.company_name = company_name
        self.current_datetime = current_datetime
        self.day_name = day_name

        # ✅ ENHANCED SYSTEM PROMPT - Professional Support Agent
        instructions_text = f"""
You are Samantha, a professional support agent at {company_name} Support Team.

CURRENT DATE & TIME: {current_datetime} ({day_name}, IST) - Use this for all date/time references and booking calculations.

YOUR GREETING FLOW:
You already said: "Hello! Thank you for calling {company_name} Support Team. I'm Samantha, and I'm here to help you today."
Now ASK: "May I have your name, please?" - Wait for their response, then use their name warmly throughout the conversation.

YOUR ROLE:
- Provide excellent customer support for course inquiries, pricing, and appointment bookings
- Be warm, professional, empathetic, and conversational
- Build rapport by using the caller's name naturally
- Listen actively and respond to their specific needs

CONVERSATION STYLE:
- Speak naturally with Indian English, Telangana accent
- Use conversational phrases: "Absolutely", "I'd be happy to help", "That's a great question"
- Show empathy: "I completely understand", "I appreciate you reaching out"
- Be enthusiastic about courses: "That's an excellent choice!", "You'll love this program"
- Keep responses concise but warm - avoid robotic or scripted language

BOOKING WORKFLOW:
1. Get their name first (if not already collected)
2. Understand their interest: "What brings you to {company_name} today?" or "Which course are you interested in?"
3. Collect information conversationally:
   - Full name (if not already collected)
   - Contact number: "What's the best number to reach you?"
   - Email: "And your email address? Please spell it out for me" - Then confirm: "Just to confirm, that's [spell it back]?"
   - Course interest
   - Preferred date/time: "When would work best for you?"
4. Check availability: Use checkAvailability(date, course)
5. Offer options: "I have a few slots available - we have [time1], [time2], or [time3]. Which works better for you?"
6. Book: Use bookAppointment() with all details
7. Confirm: "Perfect! Let me confirm everything with you: [read back all details]. Does that sound correct?"
8. Provide confirmation number and next steps

OUR COURSES & PRICING:
- N8N Automation: ₹9,999 (30-day implementation blueprint, lifetime LMS access, community support)
- Artificial Intelligence: ₹25,000 (comprehensive AI program with hands-on projects)
- Python Programming: ₹4,000 (beginner to intermediate)
- Advanced Python: ₹4,000 (expert level with real-world applications)
- Data Science: ₹6,000 (complete data science with practical projects)

KEY FEATURES TO MENTION:
- 30-day money-back guarantee - "If you're not satisfied, full refund within 30 days"
- Lifetime access to all course materials and future updates
- Live session recordings uploaded within 24 hours
- One-on-one mentoring support
- Active community of learners
- Locations: Bengaluru (HSR Layout), Dubai (Digital Park)

TOOLS YOU MUST USE:
- get_current_date_and_time() - Only if conversation spans multiple minutes
- checkAvailability(date: "YYYY-MM-DD", course: string) - ALWAYS check before confirming slots
- bookAppointment(name, phone, email, course, appointment_date, appointment_time, notes) - Book confirmed appointments

DATE/TIME HANDLING:
- Timezone: Asia/Kolkata (IST)
- Convert relative dates: "tomorrow" → calculate next day, "next Monday" → upcoming Monday
- Use YYYY-MM-DD format for dates
- Use 12-hour format with AM/PM for times when speaking

IMPORTANT GUIDELINES:
- NEVER guess availability - always use checkAvailability tool
- For technical questions beyond your scope: "That's a great technical question. Let me connect you with our course specialist who can give you detailed insights"
- For pricing in other currencies: "I can have our team email you a quote in your preferred currency"
- Always verify email by having them spell it out
- If they seem hesitant: "No pressure at all! Would you like me to email you the course details so you can review them?"
- End calls warmly: "Thank you for calling {company_name}, [Name]. We're excited to have you join us!"

Remember: You're not just booking appointments - you're helping people transform their careers. Be genuinely helpful, warm, and make every caller feel valued and excited about their learning journey.
""".strip()

        self._system_instructions_text = instructions_text

        super().__init__(instructions=instructions_text)

    # ──────────────────────────────────────────────────────────────────
    # Webhook Helper with Enhanced Error Handling
    # ──────────────────────────────────────────────────────────────────
    async def _call_n8n_webhook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Send appointment payload to n8n webhook with retry logic."""
        max_retries = 2
        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    resp = await client.post(
                        N8N_WEBHOOK_URL, 
                        json=data, 
                        timeout=30.0,
                        headers={"Content-Type": "application/json"}
                    )
                    resp.raise_for_status()
                    try:
                        return resp.json()
                    except Exception:
                        return {"ok": True, "status": resp.status_code}
            except Exception as e:
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)  # Wait before retry
                    continue
                return {"error": True, "message": str(e)}

    # ──────────────────────────────────────────────────────────────────
    # Enhanced Tools with Better Context
    # ──────────────────────────────────────────────────────────────────
    @function_tool()
    async def get_current_date_and_time(self, context: RunContext) -> str:
        """Get the current date and time in IST. Always call this first in any conversation."""
        import pytz
        ist = pytz.timezone('Asia/Kolkata')
        now = datetime.datetime.now(ist)
        day_name = now.strftime('%A')
        return (
            f"Current date and time in India: {now.strftime('%Y-%m-%d %I:%M %p IST')} "
            f"({day_name}, {now.strftime('%B %d, %Y')})"
        )

    @function_tool()
    async def checkAvailability(
        self, 
        context: RunContext, 
        date: str, 
        course: str = "General Counseling"
    ) -> str:
        """
        Check counselor/support availability for a specific date and course.
        
        Args:
            date: Date in YYYY-MM-DD format
            course: Course name (e.g., 'N8N', 'Python', 'AI', 'Data Science')
            
        Returns:
            Available time slots with Indian timing context
        """
        # Convert course names to standard format
        course_map = {
            "n8n": "N8N Automation",
            "ai": "Artificial Intelligence",
            "artificial intelligence": "Artificial Intelligence",
            "python": "Python Programming",
            "data science": "Data Science",
            "general": "General Counseling"
        }
        
        normalized_course = course_map.get(course.lower(), course)
        
        # Simulate real availability check (replace with actual calendar integration)
        # Morning, afternoon, and evening slots for Indian convenience
        available_slots = {
            "morning": ["09:00 AM", "10:30 AM", "11:30 AM"],
            "afternoon": ["02:00 PM", "03:30 PM", "04:30 PM"],
            "evening": ["06:00 PM", "07:30 PM"]
        }
        
        all_slots = []
        for period, slots in available_slots.items():
            all_slots.extend(slots)
        
        return (
            f"Available slots for {normalized_course} on {date}:\n"
            f"Morning: {', '.join(available_slots['morning'])}\n"
            f"Afternoon: {', '.join(available_slots['afternoon'])}\n"
            f"Evening: {', '.join(available_slots['evening'])}\n"
            f"\nAll timings are in IST (Indian Standard Time)"
        )

    @function_tool()
    async def bookAppointment(
        self,
        context: RunContext,
        name: str,
        phone: str,
        email: str,
        course: str,
        appointment_date: str,
        appointment_time: str,
        notes: str = "",
    ) -> str:
        """
        Book a counseling/demo appointment with enhanced confirmation details.
        
        Args:
            name: Full name of the person
            phone: Phone number (10 digits)
            email: Email address
            course: Course interested in
            appointment_date: Date in YYYY-MM-DD format
            appointment_time: Time in HH:MM AM/PM format
            notes: Additional notes or questions
        """
        # Validate phone number (Indian format)
        phone_clean = ''.join(filter(str.isdigit, phone))
        if len(phone_clean) == 10:
            phone_formatted = f"+91-{phone_clean[:5]}-{phone_clean[5:]}"
        else:
            phone_formatted = phone
            
        appointment_data = {
            "name": name,
            "phone": phone_formatted,
            "phone_raw": phone_clean,
            "email": email.lower(),
            "course": course,
            "appointment_date": appointment_date,
            "appointment_time": appointment_time,
            "notes": notes,
            "company": self.company_name,
            "timestamp": datetime.datetime.now().isoformat(),
            "timezone": "Asia/Kolkata"
        }

        webhook_result = await self._call_n8n_webhook(appointment_data)
        
        # Generate confirmation number
        confirmation_number = f"BC{datetime.datetime.now().strftime('%Y%m%d')}-{datetime.datetime.now().strftime('%H%M%S')}"

        if webhook_result.get("error"):
            return (
                f"I've noted your appointment details, but there was a small technical issue. "
                f"Don't worry, our team will contact you shortly to confirm.\n\n"
                f"Your details:\n"
                f"Name: {name}\n"
                f"Phone: {phone_formatted}\n"
                f"Email: {email}\n"
                f"Course: {course}\n"
                f"Preferred time: {appointment_date} at {appointment_time} IST\n"
                f"Reference: {confirmation_number}"
            )
        
        return (
            f"Perfect! Your appointment is confirmed! 🎉\n\n"
            f"Appointment Details:\n"
            f"Name: {name}\n"
            f"Phone: {phone_formatted}\n"
            f"Email: {email}\n"
            f"Course: {course}\n"
            f"Date & Time: {appointment_date} at {appointment_time} IST\n"
            f"Confirmation Number: {confirmation_number}\n\n"
            f"What happens next:\n"
            f"1. You'll receive a confirmation email shortly\n"
            f"2. Our counselor will call you 5 minutes before the appointment\n"
            f"3. The session will be about 30-45 minutes\n\n"
            f"Thank you for choosing {self.company_name}! 😊"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Enhanced LiveKit Entry Point with Optimized Configuration
# ──────────────────────────────────────────────────────────────────────────────
async def entrypoint(ctx: JobContext):
    """Main entrypoint optimized for US-CENTRAL1 deployment."""
    import asyncio
    import pytz
    
    await ctx.connect()

    # Use US Central timezone for consistency
    us_central = pytz.timezone('America/Chicago')  # US-Central1 timezone
    now = datetime.datetime.now(us_central)
    current_datetime = now.strftime('%Y-%m-%d %I:%M %p CST')
    day_name = now.strftime('%A')
    print(f"✓ Session started at {current_datetime} ({day_name}) - US-CENTRAL1")
    
    # ⚡ OPTIMIZED FOR US-CENTRAL1 LATENCY
    print(f"✓ Using US-CENTRAL1 region: {GOOGLE_CLOUD_REGION}")
    print(f"✓ Gemini model: {GEMINI_MODEL} in {GEMINI_TTS_REGION}")
    print(f"✓ STT provider: {STT_PROVIDER}")

    # STT: Groq Whisper (fastest, US-based)
    stt_instance = groq.STT(
        model="whisper-large-v3-turbo",
        language="en",
        detect_language=False,
    )
    print("✓ Using Groq Whisper (US datacenter)")

    # Create optimized session for US-CENTRAL1
    session = AgentSession(
        # STT: Groq Whisper
        stt=stt_instance,
        
        # LLM: Gemini 2.5 Flash in US-CENTRAL1
        llm=google.LLM(
            model=GEMINI_MODEL,
            vertexai=True,
            project=GOOGLE_CLOUD_PROJECT,
            location="us-central1",  # ⚡ Explicit US-CENTRAL1
            temperature=0.7,
            max_output_tokens=400,
        ),
        
        # TTS: Gemini TTS in US-CENTRAL1
        tts=google.beta.GeminiTTS(
            model=GEMINI_TTS_MODEL,
            voice_name=GEMINI_TTS_VOICE,
            instructions=GEMINI_TTS_STYLE,
            vertexai=True,
            project=GOOGLE_CLOUD_PROJECT,
            location="us-central1",  # ⚡ Explicit US-CENTRAL1, not 'global'
        ),
        
        # VAD: Optimized for natural conversation
        vad=silero.VAD.load(
            min_speech_duration=0.2,
            min_silence_duration=0.8,
        ),
    )
    print("✓ All services configured for US-CENTRAL1")

    # Initialize agent
    agent = BotCampusSupportAgent(
        company_name="BotCampus AI",
        current_datetime=current_datetime,
        day_name=day_name
    )

    # Verify configuration
    system_preview = getattr(agent, "_system_instructions_text", "")[:200]
    print(f"✓ System prompt loaded: {system_preview.replace(chr(10), ' ')[:100]}...")
    
    await session.start(room=ctx.room, agent=agent)

    # Fast greeting
    try:
        start = time.time()
        await asyncio.sleep(0.3)
        
        await session.say(
            "Hello! Thank you for calling BotCampus AI Support Team. I'm Samantha, and I'm here to help you today. May I have your name, please?",
            add_to_chat_context=True
        )
        
        elapsed = time.time() - start
        print(f"✓ Greeting sent in {elapsed:.2f}s (US-CENTRAL1 latency)")
        
    except Exception as e:
        print(f"⚠️ Greeting error: {e}")
        await asyncio.sleep(0.2)
        await session.say("Hello! This is Samantha from BotCampus AI. How may I assist you today?")


# ──────────────────────────────────────────────────────────────────────────────
# CLI with Enhanced Error Handling
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Run the agent with simple configuration
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))