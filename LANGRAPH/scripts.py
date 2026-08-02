from LANGRAPH.src.agent import build_graph
import re


def clean_answer(text: str) -> str:
    """Clean and structure the answer before sending it to the frontend."""
    if not text:
        return ""

    t = str(text)

    t = re.sub(r"\s*\**\s*Approved:\s*(Yes|No)\.?\s*\**", "", t, flags=re.IGNORECASE)

    t = re.sub(r"\s*-{2,}\s*", "\n", t)

    t = re.sub(r"\s*(#{1,6})\s+", r"\n\1 ", t)

    t = re.sub(r"\s+[\*\-]\s+", r"\n- ", t)

    t = re.sub(r"\n{3,}", "\n\n", t)

    return t.strip()


def run_chatbot(question):
    state = {
        "question": question,
        "context": "",
        "research_notes": "",
        "answer": "",
        "approved": False,
        "issues": [],
        "retries": 0
    }

    result = build_graph().invoke(state)
    answer = clean_answer(result.get("answer", ""))

    
    return {
        "answer": answer,
        "approved": result.get("approved", False),
        "issues": result.get("issues", [])
    } 