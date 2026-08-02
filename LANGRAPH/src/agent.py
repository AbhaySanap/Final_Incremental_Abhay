from typing import TypedDict, List
import json
import re
from langgraph.graph import StateGraph, START, END
from rag.pipeline import RAGPipeline


pipeline = RAGPipeline()

if not pipeline.chroma_dir.exists():
    print("Creating vector database...")
    pipeline.ingest()


def llm_call(prompt: str) -> str:
    response = pipeline.generator.generate(prompt)
    if isinstance(response, list):
        text_parts = []
        for item in response:
            if isinstance(item, dict):
                text_parts.append(item.get("text", ""))
            else:
                text_parts.append(str(item))
        return "\n".join(text_parts)
    return str(response)


class AgentState(TypedDict):
    question: str
    context: str
    research_notes: str
    answer: str
    approved: bool
    issues: List[str]
    retries: int


def rag_search(question: str) -> str:
    return pipeline.get_context(question)


def prepare_research(question: str, context: str) -> str:
    prompt = f"""
    You are a Research Assistant.
    Use ONLY the retrieved context.
    Question:
    {question}
    Context:
    {context}
    Prepare structured research notes.
    Include:
    - Important facts
    - Eligibility
    - Admission details
    - Policies
    - Fees (if available)
    - Deadlines (if available)
    Do not answer the user directly.
    Do not hallucinate.
    """
    return llm_call(prompt)


def researcher_node(state: AgentState):
    print("=" * 60)
    print("Running Research Agent")
    print("=" * 60)
    context = rag_search(state["question"])
    notes = prepare_research(state["question"], context)
    return {"context": context, "research_notes": notes}


def generate_response(question: str, context: str, research_notes: str) -> str:
    prompt = f"""
    You are an Educational Assistant.
    Answer the user's question using ONLY the information below.
    ====================================
    Question
    ====================================
    {question}
    ====================================
    Retrieved Context
    ====================================
    {context}
    ====================================
    Research Notes
    ====================================
    {research_notes}
    Instructions:
    1. Answer naturally.
    2. Be professional.
    3. Do not hallucinate.
    4. Do not add extra information.
    5. If information is unavailable, clearly say so.
    6. Keep the answer concise and accurate.
    """
    return llm_call(prompt)


def format_response(answer: str) -> str:
    prompt = f"""
    Format the following response:
    {answer}
    Rules:
    - Use markdown
    - Use bullet points where appropriate
    - Keep spacing clean
    - Do not change meaning
    """
    return llm_call(prompt)


def writer_node(state: AgentState):
    print("=" * 60)
    print("Running Writer Agent")
    print("=" * 60)
    answer = generate_response(
        state["question"],
        state["context"],
        state["research_notes"]
    )
    formatted_answer = format_response(answer)
    return {"answer": formatted_answer}


REJECT_PHRASES = [
    "i don't know",
    "i do not know",
    "information is unavailable",
    "information is not available",
    "not available in the context",
    "not found in the context",
    "no information",
    "cannot find",
    "can't find",
    "unable to answer",
    "i cannot answer",
    "as an ai",
    "i'm not sure",
    "im not sure",
    "sorry, i",
]

MIN_LENGTH = 80


def response_checker(answer: str):
    issues = []
    text = (answer or "").strip()
    lowered = text.lower()

    if not text:
        issues.append("Empty response generated.")
        return {"approved": False, "issues": issues}

    if len(text) < MIN_LENGTH:
        issues.append(f"Response is too short (min {MIN_LENGTH} characters).")

    for phrase in REJECT_PHRASES:
        if phrase in lowered:
            issues.append(f"Response contains weak/non-answer phrase: '{phrase}'.")
            break

    letters = re.sub(r"[^a-zA-Z]", "", text)
    if len(letters) < 25:
        issues.append("Response has almost no readable content.")

    return {"approved": len(issues) == 0, "issues": issues}


def _extract_json(text: str):
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def policy_checker(answer: str, context: str):
    prompt = f"""
    You are a strict Quality Assurance Agent.
    Your job is to verify that EVERY claim in the Generated Answer
    is directly supported by the Retrieved Context.

    Retrieved Context:
    {context}

    Generated Answer:
    {answer}

    Rules:
    - If ANY part of the answer is not supported by the context, reject it.
    - If the answer adds outside/extra information, reject it.
    - If the answer is vague, empty, or a non-answer, reject it.
    - Only approve when the answer is fully grounded in the context.

    Return ONLY valid JSON in exactly this format:
    {{
        "approved": false,
        "reason": "short explanation"
    }}
    """
    response = llm_call(prompt)
    parsed = _extract_json(response)

    if not isinstance(parsed, dict) or "approved" not in parsed:
        return {
            "approved": False,
            "reason": "QA check could not be verified; failing safe."
        }

    return {
        "approved": bool(parsed.get("approved", False)),
        "reason": parsed.get("reason", "Policy validation failed.")
    }


def critic_node(state: AgentState):
    print("=" * 60)
    print("Running Critic Agent (STRICT)")
    print("=" * 60)
    response_result = response_checker(state["answer"])
    policy_result = policy_checker(state["answer"], state["context"])

    issues = []
    issues.extend(response_result.get("issues", []))

    if not policy_result.get("approved", False):
        issues.append(policy_result.get("reason", "Policy validation failed."))

    approved = len(issues) == 0
    print(f"Critic decision -> approved={approved}, issues={issues}")

    return {
        "approved": approved,
        "issues": issues,
        "retries": state.get("retries", 0) + 1
    }


MAX_RETRIES = 2


def route_after_critic(state: AgentState) -> str:
    if state.get("approved", False):
        print("Critic approved. Ending.")
        return "end"

    if state.get("retries", 0) >= MAX_RETRIES:
        print("Max retries reached. Ending anyway.")
        return "end"

    print("Not approved. Sending back to Writer.")
    return "retry"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("Research", researcher_node)
    builder.add_node("Writer", writer_node)
    builder.add_node("Critic", critic_node)

    builder.add_edge(START, "Research")
    builder.add_edge("Research", "Writer")
    builder.add_edge("Writer", "Critic")

    builder.add_conditional_edges(
        "Critic",
        route_after_critic,
        {
            "retry": "Writer",
            "end": END
        }
    )

    return builder.compile()