"""
Letter Writer — AI-powered cover letter generation service.

Standalone FastAPI server. Receives a combined text string (user data + job info),
uses NVIDIA AI (DeepSeek V4 Flash — QUALITY tier) to generate a professional cover letter, converts it to a
clean minimal PDF, and returns the PDF binary.

Port: 5012 (configurable via PORT env var)

Endpoints:
    POST /generate           -> Generate cover letter PDF (returns application/pdf)
    POST /generate-cover-letter -> Legacy endpoint (JSON response)
    GET  /health             -> Health check
"""

import io
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from typing import Optional

import requests as http_requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fpdf import FPDF

load_dotenv()

# -- Config --
PORT = int(os.getenv("PORT", "5012"))
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_API_URL = os.getenv("NVIDIA_API_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL_QUALITY", "deepseek-ai/deepseek-v4-flash")

# -- Logging --
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("letter_writer")


def log(tag, msg):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] [letter_writer:{tag}] {msg}", flush=True)


# -- System prompt --
PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text().strip() if PROMPT_PATH.exists() else ""


# =====================================================
#  AI
# =====================================================

def ai_chat(system_prompt: str, user_message: str) -> Optional[str]:
    """Call NVIDIA AI (MiniMax M3). Returns raw text or None on failure."""
    if not NVIDIA_API_KEY:
        logger.warning("NVIDIA_API_KEY not set")
        return None

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_message})

    for attempt in range(3):
        try:
            resp = http_requests.post(
                NVIDIA_API_URL,
                headers={
                    "Authorization": f"Bearer {NVIDIA_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": NVIDIA_MODEL,
                    "messages": messages,
                    "max_tokens": 2048,
                    "temperature": 0.7,
                    "top_p": 0.95,
                },
                timeout=90,
            )

            if resp.status_code != 200:
                logger.error(f"NVIDIA API error ({resp.status_code}, attempt {attempt + 1}/3): {resp.text[:200]}")
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                continue

            data = resp.json()
            content = (data.get("choices", [{}])[0].get("message", {}).get("content", "") or "").strip()
            if content:
                return content
            logger.warning("Empty response from NVIDIA API")
            return None
        except Exception as e:
            logger.error(f"NVIDIA API error (attempt {attempt + 1}/3): {e}")
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    return None


# =====================================================
#  PDF GENERATION
# =====================================================

def _sanitize_latin1(text: str) -> str:
    """Replace Unicode characters that latin-1 can't encode with safe equivalents."""
    replacements = {
        "—": "-",   # em dash
        "–": "-",   # en dash
        "‘": "'",   # left single quote
        "’": "'",   # right single quote
        "“": '"',   # left double quote
        "”": '"',   # right double quote
        "…": "...", # ellipsis
        "•": "-",   # bullet
        " ": " ",   # non-breaking space
        "​": "",    # zero-width space
        "‐": "-",   # hyphen
        "‑": "-",   # non-breaking hyphen
        "‒": "-",   # figure dash
        "―": "-",   # horizontal bar
        "′": "'",   # prime
        "″": '"',   # double prime
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    # Catch any remaining non-latin-1 characters
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf(letter_text: str, candidate_name: str = "") -> bytes:
    """
    Convert plain letter text into a clean minimal PDF.
    Professional white background, no heavy branding.
    """
    letter_text = _sanitize_latin1(letter_text)
    candidate_name = _sanitize_latin1(candidate_name)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=25)
    pdf.add_page()

    # -- Fonts (built-in) --
    # Use Helvetica for a clean, modern look
    pdf.set_font("Helvetica", size=10)

    # -- Date at top right --
    today = datetime.now().strftime("%B %d, %Y")
    pdf.set_font("Helvetica", size=9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 6, today, align="R", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)

    # -- Letter body --
    pdf.set_font("Helvetica", size=10.5)
    pdf.set_text_color(30, 30, 30)

    lines = letter_text.split("\n")
    for line in lines:
        stripped = line.strip()
        if not stripped:
            pdf.ln(5)
            continue

        # Check if this is the greeting or sign-off line
        if stripped.startswith("Dear ") or stripped.endswith(",") and len(stripped) < 40:
            pdf.set_font("Helvetica", size=10.5)
            pdf.multi_cell(0, 5.5, stripped)
            pdf.ln(3)
        elif stripped == candidate_name or (candidate_name and stripped.endswith(candidate_name)):
            # Name after sign-off -- slightly bold
            pdf.set_font("Helvetica", "B", size=10.5)
            pdf.multi_cell(0, 5.5, stripped)
            pdf.set_font("Helvetica", size=10.5)
        else:
            pdf.multi_cell(0, 5.5, stripped)

    # Return PDF bytes
    return bytes(pdf.output())


# =====================================================
#  APP
# =====================================================

app = FastAPI(title="Letter Writer", version="2.0.0")


@app.get("/health")
async def health():
    return {"service": "letter_writer", "status": "ok", "port": PORT, "ai": bool(NVIDIA_API_KEY)}


@app.post("/generate")
async def generate(request: Request):
    """
    Generate a cover letter PDF from a combined text string.

    Input:  { "text": "all user data + job title + description in one string" }
    Output: application/pdf binary
    """
    data = await request.json()
    text = data.get("text", "")

    log("generate", "--- GENERATE COVER LETTER PDF ---")
    log("generate", f"Input length: {len(text)} chars")

    if not text or len(text.strip()) < 20:
        raise HTTPException(400, "text field required (combined user data + job info)")

    # -- AI generates letter text --
    t0 = time.time()
    letter_text = ai_chat(SYSTEM_PROMPT, text)
    ai_time = round(time.time() - t0, 2)

    if not letter_text:
        log("generate", f"AI failed after {ai_time}s -- using fallback")
        letter_text = (
            "Dear Hiring Manager,\n\n"
            "I am writing to express my interest in this position. "
            "I believe my skills and experience make me a strong candidate for this role.\n\n"
            "I look forward to the opportunity to discuss my qualifications further.\n\n"
            "Best regards,\n"
            "Applicant"
        )

    log("generate", f"Letter generated in {ai_time}s -- {len(letter_text)} chars")

    # -- Extract candidate name from the letter (last non-empty line) --
    name_lines = [l.strip() for l in letter_text.strip().split("\n") if l.strip()]
    candidate_name = name_lines[-1] if name_lines else ""

    # -- Convert to PDF --
    t1 = time.time()
    pdf_bytes = generate_pdf(letter_text, candidate_name)
    pdf_time = round(time.time() - t1, 4)

    log("generate", f"PDF generated in {pdf_time}s -- {len(pdf_bytes)} bytes")
    log("generate", "--- COVER LETTER PDF COMPLETE ---")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "inline; filename=cover_letter.pdf"},
    )


@app.post("/generate-cover-letter")
async def generate_cover_letter_legacy(request: Request):
    """
    Legacy endpoint -- kept for backward compatibility.
    Accepts structured JSON, returns letter_data JSON.
    """
    data = await request.json()
    user_data = data.get("user_data", {})
    job_title = data.get("job_title", "Professional")

    log("legacy", "--- LEGACY GENERATE COVER LETTER ---")
    log("legacy", f"User: {user_data.get('full_name') or user_data.get('name', '?')}")
    log("legacy", f"Job title: {job_title}")

    if not user_data:
        raise HTTPException(400, "user_data required")

    user_text = _format_user_data(user_data)
    prompt = f"Job title: {job_title}\n\nCandidate data:\n{user_text}"

    t0 = time.time()
    letter_text = ai_chat(SYSTEM_PROMPT, prompt)
    ai_time = round(time.time() - t0, 2)

    if letter_text:
        log("legacy", f"Letter generated in {ai_time}s")
        # Parse into structured format for legacy callers
        lines = [l for l in letter_text.split("\n") if l.strip()]
        greeting = lines[0] if lines else "Dear Hiring Manager,"
        name = lines[-1] if len(lines) > 1 else user_data.get("full_name", "")
        sign_off = lines[-2] if len(lines) > 2 else "Best regards,"
        paragraphs = [l for l in lines[1:-2] if l.strip()] if len(lines) > 3 else [letter_text]
        letter_data = {
            "greeting": greeting,
            "paragraphs": paragraphs,
            "sign_off": sign_off,
            "name": name,
        }
    else:
        log("legacy", f"AI failed after {ai_time}s -- fallback letter")
        name = user_data.get("full_name") or user_data.get("name", "")
        letter_data = {
            "greeting": "Dear Hiring Manager,",
            "paragraphs": [
                f"I am writing to express my interest in the {job_title} position.",
                "I believe my skills and experience make me a strong candidate for this role.",
                "I look forward to the opportunity to discuss my qualifications further.",
            ],
            "sign_off": "Best regards,",
            "name": name,
        }

    return {"letter_data": letter_data}


# =====================================================
#  HELPERS
# =====================================================

def _format_user_data(user_data: dict) -> str:
    parts = [
        f"Name: {user_data.get('full_name') or user_data.get('name', 'Unknown')}",
        f"Email: {user_data.get('email', '')}",
        f"Location: {user_data.get('city', '')}, {user_data.get('country', '')}",
    ]
    if user_data.get("phone"):
        parts.append(f"Phone: {user_data['phone']}")
    if user_data.get("languages"):
        langs = user_data["languages"]
        parts.append(f"Languages: {', '.join(langs) if isinstance(langs, list) else langs}")
    if user_data.get("target_roles"):
        roles = user_data["target_roles"]
        parts.append(f"Target roles: {', '.join(roles) if isinstance(roles, list) else roles}")
    for a in user_data.get("profile_answers", []):
        ans = a.get("answer", "")
        if isinstance(ans, list):
            ans = ", ".join(ans)
        parts.append(f"Q: {a.get('question', '')}\nA: {ans}")
    return "\n".join(parts)


# =====================================================
#  START
# =====================================================

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    log("start", f"Letter Writer v2.0 starting on port {PORT}")
    log("start", f"NVIDIA API: {'ready' if NVIDIA_API_KEY else 'NOT SET'}")
    log("start", f"PDF engine: fpdf2")
    uvicorn.run("server:app", host="0.0.0.0", port=PORT, reload=False, log_level="info")
