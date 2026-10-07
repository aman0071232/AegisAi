import os
import time

from dotenv import load_dotenv
from google import genai


load_dotenv()


api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is not configured")


client = genai.Client(api_key=api_key)


MODEL_NAME = "gemini-3.6-flash"


def ask_gemini(prompt: str) -> str:
    """
    Send a prompt to Gemini.

    Handles:
    - Temporary 503/unavailable errors with exponential backoff.
    - 429 quota errors without wasting additional requests.
    """

    max_attempts = 3

    for attempt in range(max_attempts):

        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if not response.text:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            return response.text

        except Exception as error:

            error_message = str(error)

            # ---------------------------------------------------------
            # 429 — QUOTA EXCEEDED
            # ---------------------------------------------------------
            #
            # Do NOT retry this automatically.
            #
            # If the daily free-tier quota is exhausted, retrying
            # immediately only wastes requests and does not solve
            # the problem.
            #
            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
                or "quota" in error_message.lower()
                or "quota exceeded" in error_message.lower()
            ):
                raise RuntimeError(
                    "Gemini API quota has been exhausted. "
                    "The AegisAI analysis engine can continue using "
                    "verified local analysis, but Gemini-powered "
                    "explanations are temporarily unavailable."
                ) from error

            # ---------------------------------------------------------
            # 503 — TEMPORARY SERVICE UNAVAILABLE
            # ---------------------------------------------------------

            temporary_error = (
                "503" in error_message
                or "UNAVAILABLE" in error_message
                or "high demand" in error_message.lower()
                or "temporarily unavailable" in error_message.lower()
            )

            if not temporary_error:
                raise

            # Last retry failed
            if attempt == max_attempts - 1:
                raise RuntimeError(
                    "Gemini is temporarily unavailable after "
                    f"{max_attempts} attempts. Please try again later."
                ) from error

            # Exponential backoff:
            #
            # attempt 1 -> 2 seconds
            # attempt 2 -> 4 seconds
            wait_time = 2 ** (attempt + 1)

            time.sleep(wait_time)