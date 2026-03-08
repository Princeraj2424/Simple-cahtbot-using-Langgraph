from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from typing import Literal
from groq import Groq
from pydantic import BaseModel
from dotenv import load_dotenv
from langsmith import traceable
import os

load_dotenv()

# schema
class DetectCallResponse(BaseModel):
    is_question_ai: bool

class CodingAiResponse(BaseModel):
    answer: str

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class State(TypedDict):
    user_message: str
    ai_message: str
    is_coding_questions: bool

@traceable
def detect_query(state: State):
    user_message = state.get("user_message")

    SYSTEM_PROMPT = """
    you are an AI assistant. Your job is to detect if the user query is related to coding questions or not. 
    Answer with 'YES' if it's coding related, 'NO' if it's not coding related.
    """

    result = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
    )

    response_text = result.choices[0].message.content.lower()
    is_coding = "yes" in response_text or "true" in response_text or "coding" in response_text

    state["is_coding_questions"] = is_coding
    return state


def route_edge(state: State) -> Literal["solve_coding_question", "solve_simple_questions"]:
    is_coding_questions = state.get("is_coding_questions")

    if is_coding_questions:
        return "solve_coding_question"
    else:
        return "solve_simple_questions"


@traceable
def solve_coding_question(state: State):
    user_message = state.get("user_message")

    SYSTEM_PROMPT = """
    you are an AI assistant. your job is to chat with user and help with coding questions.
    """

    result = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    )

    state["ai_message"] = result.choices[0].message.content
    return state


@traceable
def solve_simple_questions(state: State):
    user_message = state.get("user_message")

    SYSTEM_PROMPT = """
    you are an AI assistant. your job is to chat with user and answer simple questions.
    """

    result = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    )

    state["ai_message"] = result.choices[0].message.content
    return state


# graph builder
graph_builder = StateGraph(State)

graph_builder.add_node("detect_query", detect_query)
graph_builder.add_node("solve_coding_question", solve_coding_question)
graph_builder.add_node("solve_simple_questions", solve_simple_questions)

graph_builder.add_edge(START, "detect_query")
graph_builder.add_conditional_edges("detect_query", route_edge)
graph_builder.add_edge("solve_coding_question", END)
graph_builder.add_edge("solve_simple_questions", END)

graph = graph_builder.compile()


@traceable
def call_graph():

    while True:

        user_input = input("You: ")

        state = {
            "user_message": user_input,
            "ai_message": "",
            "is_coding_questions": False
        }

        result = graph.invoke(state)

        print("Bot:", result["ai_message"])


if __name__ == "__main__":
    call_graph()