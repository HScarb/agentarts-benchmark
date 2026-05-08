import logging
import os
import time

from openai import OpenAI
import json

logger = logging.getLogger(__name__)

client = OpenAI(
    api_key=os.getenv("JUDGE_LLM_API_KEY"),
    base_url=os.getenv("JUDGE_LLM_BASE_URL"),
)

JUDGE_LLM_MODEL = os.getenv("JUDGE_LLM_MODEL", "gpt-4o-mini")
MAX_RETRIES = 3

ACCURACY_PROMPT = """
Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
    (1) a question (posed by one user to another user),
    (2) a 'gold' (ground truth) answer,
    (3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold_answer}
Generated answer: {generated_answer}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


def evaluate_llm_judge(question: str, gold_answer: str, generated_answer: str) -> int:
    """Evaluate the generated answer against the gold answer using an LLM judge."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=JUDGE_LLM_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": ACCURACY_PROMPT.format(
                            question=question,
                            gold_answer=gold_answer,
                            generated_answer=generated_answer,
                        ),
                    }
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            content = response.choices[0].message.content
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    label = parsed.get("label", "")
                else:
                    label = str(parsed)
            except (json.JSONDecodeError, TypeError):
                label = content
            return 1 if "CORRECT" in label.upper() and "WRONG" not in label.upper() else 0
        except Exception:
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            logger.exception("LLM Judge failed after %d retries", MAX_RETRIES)
            return 0
