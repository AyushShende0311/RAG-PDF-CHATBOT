"""
generator.py
------------
Handles prompt construction and LLM response generation.

Provider priority (first key found wins):
    1. Google Gemini  ← preferred (GCP-native, best fit for this stack)
    2. Anthropic Claude
    3. OpenAI GPT-4o
"""

import os
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable assistant that answers questions \
based strictly on the provided context excerpts from a document.

Rules:
- Answer ONLY from the context below. Do not use outside knowledge.
- If the answer is not in the context, say: "I don't have enough information \
in the document to answer this question."
- Be concise and accurate.
- When relevant, mention the page number where the information was found.
"""


def build_user_prompt(question: str, chunks: List[Dict]) -> str:
    """Construct the user prompt by injecting retrieved context chunks."""
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[Excerpt {i} — Page {chunk['page']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    return f"""Context from the document:
{context}

Question: {question}

Answer:"""


# ── LLM routing ───────────────────────────────────────────────────────────────
def generate_answer(question: str, chunks: List[Dict]) -> str:
    """
    Generate an answer grounded in the retrieved chunks.

    Provider priority:
        1. Google Gemini  (GOOGLE_API_KEY)   ← preferred for GCP deployments
        2. Anthropic Claude (ANTHROPIC_API_KEY)
        3. OpenAI GPT-4o  (OPENAI_API_KEY)

    Raises EnvironmentError if no key is configured.
    """
    user_prompt = build_user_prompt(question, chunks)

    google_key   = os.getenv("GOOGLE_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key   = os.getenv("OPENAI_API_KEY")

    if google_key:
        logger.info("Using LLM provider: Google Gemini")
        return _call_gemini(user_prompt)
    elif anthropic_key:
        logger.info("Using LLM provider: Anthropic Claude")
        return _call_anthropic(user_prompt)
    elif openai_key:
        logger.info("Using LLM provider: OpenAI GPT-4o")
        return _call_openai(user_prompt)
    else:
        raise EnvironmentError(
            "No LLM API key found. "
            "Set GOOGLE_API_KEY (Gemini), ANTHROPIC_API_KEY, or OPENAI_API_KEY."
        )


# ── Provider implementations ──────────────────────────────────────────────────

def _call_gemini(user_prompt: str) -> str:
    """
    Call Google Gemini 1.5 Flash via the google-generativeai SDK.

    Gemini uses a combined system+user prompt via system_instruction.
    Gemini 1.5 Flash is used — fast, cost-efficient, and GCP-native.
    For higher quality at the cost of latency, swap to gemini-1.5-pro.
    """
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    model = genai.GenerativeModel(
        model_name="gemini-1.5-flash",          # swap to gemini-1.5-pro for higher quality
        system_instruction=SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=0.0,                     # deterministic — critical for factual RAG
            max_output_tokens=1024,
        ),
    )

    response = model.generate_content(user_prompt)
    return response.text


def _call_anthropic(user_prompt: str) -> str:
    """Call Anthropic Claude Sonnet."""
    from anthropic import Anthropic

    client = Anthropic()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


def _call_openai(user_prompt: str) -> str:
    """Call OpenAI GPT-4o."""
    from openai import OpenAI

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content
