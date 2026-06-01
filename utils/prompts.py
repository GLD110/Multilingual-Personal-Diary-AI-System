from typing import Dict


INSTRUCTIONS: Dict[str, str] = {
    "zh": "请根据以下日记内容回答问题：",
    "ja": "以下の日記に基づいて質問に答えてください：",
    "ko": "다음 일기를 바탕으로 질문에 답하세요:",
    "ru": "Ответь на вопрос, основываясь на дневнике:",
    "en": "Answer based on my diary:",
}


def build_prompt(*, instruction_language: str, context: str, question: str) -> str:
    instruction = INSTRUCTIONS.get(instruction_language, INSTRUCTIONS["en"])
    return f"""
{instruction}

{context}

Question:
{question}

Answer in the SAME language as the question.
Provide thoughtful and reflective insights.
""".strip()

