"""OpenRouter API calls for fact-checking with Gemini 3 Pro."""

import asyncio
import json
from dataclasses import dataclass
from datetime import date

import aiohttp

from card_formatter import FormattedNote


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-3-pro-preview"

def get_system_prompt() -> str:
    today = date.today().strftime("%B %d, %Y")
    return f"""You are a fact-checker. Your job is to identify factual errors in flashcards.

IMPORTANT: Today's date is {today}. Your knowledge may be outdated. If a flashcard mentions events, discoveries, or facts from recent years (2024-2025), do NOT flag them as errors unless you are absolutely certain they are wrong. Give the benefit of the doubt to recent information.

Examine the flashcard content carefully and determine if it contains any factual errors.

Types of errors to look for:
- Factual: Wrong facts, dates, names, or information
- Logical: Flawed reasoning or contradictions
- Mathematical: Wrong equations, calculations, or mathematical identities

Do NOT flag:
- Typos or spelling mistakes
- Formatting issues
- Style preferences
- Simplifications that are technically correct
- Missing context (unless it makes the statement false)
- Information that might be true but is beyond your knowledge cutoff

Respond with valid JSON only, no other text:
{{
  "has_error": true/false,
  "error_type": "factual" | "logical" | "mathematical" | "none",
  "explanation": "Brief explanation if error found, empty string if no error",
  "confidence": 0-100
}}

The confidence field should be your probability estimate (0-100) that there IS an error.
- 0 means you're certain there is NO error
- 100 means you're certain there IS an error
- Use values in between for uncertainty"""


# Pricing per million tokens (OpenRouter Gemini 3 Pro)
INPUT_PRICE_PER_M = 2.0
OUTPUT_PRICE_PER_M = 12.0


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def cost(self) -> float:
        """Calculate cost in USD."""
        input_cost = (self.prompt_tokens / 1_000_000) * INPUT_PRICE_PER_M
        output_cost = (self.completion_tokens / 1_000_000) * OUTPUT_PRICE_PER_M
        return input_cost + output_cost


@dataclass
class CheckResult:
    note_id: int
    note_type: str
    content_preview: str
    has_error: bool
    error_type: str
    explanation: str
    confidence: int
    usage: TokenUsage | None = None
    raw_response: str | None = None
    error_message: str | None = None


MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


async def check_note(
    session: aiohttp.ClientSession,
    note: FormattedNote,
    api_key: str,
    semaphore: asyncio.Semaphore,
) -> CheckResult:
    """Check a single note for factual errors with retries.

    Args:
        session: aiohttp session for making requests
        note: The formatted note to check
        api_key: OpenRouter API key
        semaphore: Semaphore to limit concurrency

    Returns:
        CheckResult with the LLM's assessment
    """
    async with semaphore:
        # Build the message content
        content = []

        # Add text content
        if note.text_content:
            content.append({
                "type": "text",
                "text": f"Flashcard content:\n\n{note.text_content}"
            })

        # Add images
        for img in note.images:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{img['mime_type']};base64,{img['base64']}"
                }
            })

        # If no content, skip
        if not content:
            return CheckResult(
                note_id=note.note_id,
                note_type=note.note_type,
                content_preview=note.content_preview,
                has_error=False,
                error_type="none",
                explanation="",
                confidence=0,
                error_message="No content to check",
            )

        payload = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "max_tokens": 16000,  # Gemini 3 Pro uses tokens for reasoning, needs more headroom
        }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/anki-error-checker",
        }

        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                async with session.post(
                    OPENROUTER_API_URL,
                    json=payload,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        last_error = f"API error {response.status}: {error_text[:200]}"
                        if attempt < MAX_RETRIES - 1:
                            await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                            continue
                        break  # Exit loop to return error

                    data = await response.json()

                    # Check response structure
                    if "choices" not in data:
                        last_error = f"Unexpected API response: {str(data)[:300]}"
                        if attempt < MAX_RETRIES - 1:
                            await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                            continue
                        break

                    raw_content = data["choices"][0]["message"]["content"]

                    # Extract token usage
                    usage = None
                    if "usage" in data:
                        u = data["usage"]
                        usage = TokenUsage(
                            prompt_tokens=u.get("prompt_tokens", 0),
                            completion_tokens=u.get("completion_tokens", 0),
                            total_tokens=u.get("total_tokens", 0),
                        )

                    # Check for empty response
                    if not raw_content:
                        last_error = f"Empty response. Full API data: {str(data)[:500]}"
                        if attempt < MAX_RETRIES - 1:
                            await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                            continue
                        break

                    # Parse JSON response
                    json_match = raw_content
                    if "```json" in raw_content:
                        json_match = raw_content.split("```json")[1].split("```")[0]
                    elif "```" in raw_content:
                        json_match = raw_content.split("```")[1].split("```")[0]

                    result = json.loads(json_match.strip())

                    return CheckResult(
                        note_id=note.note_id,
                        note_type=note.note_type,
                        content_preview=note.content_preview,
                        has_error=result.get("has_error", False),
                        error_type=result.get("error_type", "none"),
                        explanation=result.get("explanation", ""),
                        confidence=int(result.get("confidence", 0)),
                        usage=usage,
                        raw_response=raw_content,
                    )

            except json.JSONDecodeError as e:
                last_error = f"JSON parse error: {e}"
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                    continue
                break
            except asyncio.TimeoutError:
                last_error = "Request timeout"
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_error = f"Error: {type(e).__name__}: {e}"
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY * (attempt + 1))
                    continue
                break

        # All retries exhausted
        return CheckResult(
            note_id=note.note_id,
            note_type=note.note_type,
            content_preview=note.content_preview,
            has_error=False,
            error_type="none",
            explanation="",
            confidence=0,
            error_message=f"{last_error} (after {MAX_RETRIES} attempts)",
        )


async def check_notes_batch(
    notes: list[FormattedNote],
    api_key: str,
    concurrency: int = 30,
    progress_callback=None,
    result_callback=None,
) -> list[CheckResult]:
    """Check multiple notes concurrently.

    Args:
        notes: List of formatted notes to check
        api_key: OpenRouter API key
        concurrency: Maximum concurrent requests
        progress_callback: Optional callback(completed, total) for progress updates
        result_callback: Optional callback(result) called immediately for each result

    Returns:
        List of CheckResults
    """
    semaphore = asyncio.Semaphore(concurrency)
    results = []
    completed = 0

    async with aiohttp.ClientSession() as session:
        tasks = [
            check_note(session, note, api_key, semaphore)
            for note in notes
        ]

        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1
            if progress_callback:
                progress_callback(completed, len(notes))
            if result_callback:
                result_callback(result)

    return results
