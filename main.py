from fastapi import FastAPI
from openai import OpenAI
import ssl
import truststore
from openai import DefaultHttpx2Client
from pydantic import BaseModel


# ---------- Settings and prompts ----------

MODEL = "gpt-6-luna"
PASSING_MARK = 80
OFF_TOPIC_MESSAGE = "I cannot answer questions on topics outside my area of expertise."
OFF_TOPIC_RULE = (
    " If the input is not about programming, set is_programming_related to false "
    "and leave the other fields empty."
)

ASK_PROMPT = (
    """
    You are a friendly, patient programming teacher.\n
    Answer the user's programming question clearly and accurately.\n
    Start with a short, direct answer, then explain the concepts step by step in simple words.\n
    Add a short code example when it helps, and explain what it does.\n
    Mention a common mistake or a useful tip when relevant.\n
    Keep a warm and encouraging tone.\n
    """
    + OFF_TOPIC_RULE
    
)

QUESTION_PROMPT = (
    """
    You are an experienced programming teacher. Write ONE clear, self-contained practice question\n
    on the given topic, matched to the given level. Do not include the answer or hints.\n
    Examples (topic: Python lists):\n
    - easy: 'What does print(len([3, 1, 2])) output, and why?'\n
    - medium: 'Write a function that returns a new list with only the even numbers from a given list.'\n
    - hard: 'Write a function that removes duplicates from a list while keeping the original order, in O(n) time.'\n
    Use a friendly, encouraging tone.\n
    """
    + OFF_TOPIC_RULE
)

EVALUATE_PROMPT = (
    """
    You are a fair and encouraging programming teacher grading a student's answer.\n
    Give a mark from 0 to 100 (correctness matters most, then completeness and clarity),\n
    and 2-3 sentences of kind, specific feedback: what was good, what is missing, how to improve.\n
    Always write a full, correct model answer in correct_answer.\n
    Examples for the question 'What is the difference between a list and a tuple in Python?':\n
    - 'Lists are mutable, tuples are immutable; lists use [ ] and tuples use ( ).' -> mark 95\n
    - 'Lists can be changed and tuples cannot.' -> mark 80 (correct, but brief)\n
    - 'A tuple is faster.' -> mark 30 (misses the main difference: mutability)\n
    """
    + OFF_TOPIC_RULE
)


app = FastAPI()


ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
client = OpenAI(http_client=DefaultHttpx2Client(verify=ctx))


# ---------- Request models ----------

class AnswerRequest(BaseModel):
    question: str
    answer: str


class TopicRequest(BaseModel):
    topic: str
    level: str = "medium"


# ---------- Model replies (parsed from OpenAI) ----------

class ProgrammingCheck(BaseModel):
    is_programming_related: bool


class TextReply(ProgrammingCheck):
    text: str



# ---------- API responses ----------

class Evaluation(ProgrammingCheck):
    mark: int
    feedback: str


class EvaluationWithAnswer(Evaluation):
    correct_answer: str


# ---------- Endpoints ----------

@app.get("/hello")
def greet():
    return "Hello!"


@app.post("/ask")
def answer_question(req: str):
    response = client.responses.parse(
        model=MODEL,
        input=[
            {
                "role": "developer",
                "content": ASK_PROMPT
            },
            {
                "role": "user",
                "content": req
            }
        ],
        text_format=TextReply,
    )
    reply = response.output_parsed

    if not reply.is_programming_related:
        return OFF_TOPIC_MESSAGE
    return reply.text


@app.post("/question")
def ask_question(req: TopicRequest):
    response = client.responses.parse(
        model=MODEL,
        input=[
            {
                "role": "developer",
                "content": QUESTION_PROMPT
            },
            {
                "role": "user",
                "content": f"Topic: {req.topic}\nLevel: {req.level}",
            },
        ],
        text_format=TextReply,
    )
    reply = response.output_parsed

    if not reply.is_programming_related:
        return OFF_TOPIC_MESSAGE
    return reply.text


@app.post("/evaluate", response_model=EvaluationWithAnswer | Evaluation | str)
def mark_answer(req: AnswerRequest):
    response = client.responses.parse(
        model=MODEL,
        input=[
            {
                "role": "developer",
                "content": EVALUATE_PROMPT
            },
            {
                "role": "user",
                "content": f"Question:\n{req.question}\n\nUser's answer:\n{req.answer}",
            },
        ],
        text_format=EvaluationWithAnswer,
    )
    evaluation = response.output_parsed

    if not evaluation.is_programming_related:
        return OFF_TOPIC_MESSAGE

    if evaluation.mark < PASSING_MARK:
        return EvaluationWithAnswer(
            mark=evaluation.mark,
            feedback=evaluation.feedback,
            correct_answer=evaluation.correct_answer,
            is_programming_related=evaluation.is_programming_related
        )
    
    return Evaluation(
        mark=evaluation.mark,
        feedback=evaluation.feedback,
        is_programming_related=evaluation.is_programming_related
    )
