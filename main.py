import os
import re
import logging
from typing import List, Tuple, Dict, Any
import trafilatura
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import openai
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set.")

URLS = {
    "ai": "https://abit.itmo.ru/program/master/ai",
    "ai_product": "https://abit.itmo.ru/program/master/ai_product",
}

RELEVANT_EXAMPLES = [
    "Какие курсы в магистратуре по AI?",
    "Расскажи про учебный план ИИ.",
    "Какие специальности можно получить?",
    "Есть ли стажировки?",
    "Какие требования к поступлению?",
    "Какие карьерные перспективы?",
    "Чем отличаются программы ИИ и ИИ-продукт?",
    "Нужно ли иметь профильное образование?",
    "Какие стипендии доступны?",
    "Какие партнеры у программы?",
    "Расскажи про проектный подход.",
    "Как проходит обучение?",
    "Какие направления подготовки?",
    "Есть ли общежитие?",
    "Какие формы обучения доступны?",
]
IRRELEVANT_EXAMPLES = [
    "Как приготовить борщ?",
    "Кто выиграл чемпионат мира по футболу?",
    "Расскажи анекдот.",
    "Какая погода в Париже?",
    "Сколько стоит биткоин?",
    "Как добраться до Красной площади?",
    "Рекомендуй фильм.",
    "Какая столица Франции?",
    "Сколько калорий в яблоке?",
    "Почему небо голубое?",
    "Как работает двигатель внутреннего сгорания?",
    "Напиши сочинение на тему 'Лето'.",
    "Переведи 'Hello' на французский.",
    "Рассчитай интеграл от x^2.",
    "Кто такой Пушкин?",
]


class ContentStore:
    def __init__(self):
        self.content: Dict[str, str] = {}  # {program_name: full_text}
        self.chunks: Dict[str, List[str]] = {}  # {program_name: [chunk1, chunk2, ...]}
        self.vectorizers: Dict[str, TfidfVectorizer] = {}  # {program_name: vectorizer}
        self.tfidf_matrices: Dict[str, Any] = {}  # {program_name: tfidf_matrix}
        self.intent_vectorizer = TfidfVectorizer()
        self.intent_matrix = None  # Matrix for intent classification


content_store = ContentStore()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_and_parse_content(url: str) -> str:
    """Fetches and parses text content from a URL."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(
                downloaded, include_comments=False, include_tables=False
            )
            logger.info(f"Fetched content from {url[:50]}...")
            return text if text else ""
        else:
            logger.error(f"Failed to fetch {url}")
            return ""
    except Exception as e:
        logger.error(f"Error fetching/parsing {url}: {e}")
        return ""


def preprocess_text(text: str) -> str:
    """Basic text preprocessing."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, max_chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Chunks text based on approximate character count with overlap."""
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks = []
    current_chunk_parts = []
    current_chunk_size = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if (
            current_chunk_size + sentence_len + len(current_chunk_parts)
            > max_chunk_size
            and current_chunk_parts
        ):
            chunks.append(" ".join(current_chunk_parts))
            overlap_parts = (
                current_chunk_parts[
                    -(overlap // (max(1, len(sentence) if sentence else 1))) :
                ]
                if sentence
                else []
            )
            current_chunk_parts = overlap_parts + [sentence]
            current_chunk_size = sum(len(p) for p in overlap_parts) + sentence_len
        else:
            current_chunk_parts.append(sentence)
            current_chunk_size += sentence_len + (
                1 if current_chunk_parts else 0
            )  # +1 for space

    if current_chunk_parts:
        chunks.append(" ".join(current_chunk_parts))

    logger.info(f"Created {len(chunks)} chunks.")
    return chunks


def build_vector_stores():
    """Fetches content, chunks it, and builds TF-IDF vector stores."""
    logger.info("Starting to build vector stores...")
    for program_name, url in URLS.items():
        logger.info(f"Processing {program_name}...")
        raw_text = fetch_and_parse_content(url)
        if not raw_text:
            logger.warning(f"No content fetched for {program_name}")
            continue
        processed_text = preprocess_text(raw_text)
        chunks = chunk_text(processed_text)
        content_store.content[program_name] = processed_text
        content_store.chunks[program_name] = chunks

        if chunks:  # Only vectorize if chunks exist
            vectorizer = TfidfVectorizer(
                max_features=5000, stop_words=None
            )  # Adjust max_features if needed
            tfidf_matrix = vectorizer.fit_transform(chunks)
            content_store.vectorizers[program_name] = vectorizer
            content_store.tfidf_matrices[program_name] = tfidf_matrix
            logger.info(
                f"Built vector store for {program_name} with {len(chunks)} chunks."
            )
        else:
            logger.warning(f"No chunks created for {program_name}")

    all_intent_examples = RELEVANT_EXAMPLES + IRRELEVANT_EXAMPLES
    content_store.intent_vectorizer.fit(all_intent_examples)
    content_store.intent_matrix = content_store.intent_vectorizer.transform(
        all_intent_examples
    )
    logger.info("Built intent classification vector store.")


def is_relevant_query(query: str, threshold: float = 0.1) -> bool:
    """Classifies a query as relevant or not based on cosine similarity to examples."""
    if content_store.intent_matrix is None:
        logger.warning("Intent classifier not built. Assuming query is relevant.")
        return True

    query_vec = content_store.intent_vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, content_store.intent_matrix).flatten()

    num_relevant = len(RELEVANT_EXAMPLES)
    avg_sim_relevant = similarities[:num_relevant].mean() if num_relevant > 0 else 0
    avg_sim_irrelevant = (
        similarities[num_relevant:].mean() if len(IRRELEVANT_EXAMPLES) > 0 else 0
    )

    logger.info(
        f"Query: '{query}' | Avg Sim Relevant: {avg_sim_relevant:.4f} | Avg Sim Irrelevant: {avg_sim_irrelevant:.4f}"
    )
    return avg_sim_relevant > avg_sim_irrelevant and avg_sim_relevant > threshold


def retrieve_relevant_chunks(
    query: str, top_k: int = 3
) -> List[Tuple[str, str, float]]:
    """Retrieves top_k most relevant chunks from both programs."""
    retrieved = []
    query_lower = query.lower()
    target_programs = []
    if (
        "ai_product" in query_lower
        or "ai-прод" in query_lower
        or "продукт" in query_lower
    ):
        target_programs.append("ai_product")
    if "ai" in query_lower or "искусственн" in query_lower or "машинн" in query_lower:
        target_programs.append("ai")

    if not target_programs:
        target_programs = list(URLS.keys())

    for program_name in target_programs:
        vectorizer = content_store.vectorizers.get(program_name)
        tfidf_matrix = content_store.tfidf_matrices.get(program_name)
        chunks = content_store.chunks.get(program_name, [])

        if vectorizer is None or tfidf_matrix is None or not chunks:
            logger.warning(f"Vector store for {program_name} not found or empty.")
            continue

        query_vec = vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-top_k:][::-1]

        for idx in top_indices:
            if similarities[idx] > 0.01:
                retrieved.append((program_name, chunks[idx], similarities[idx]))

    retrieved.sort(key=lambda x: x[2], reverse=True)
    logger.info(f"Retrieved {len(retrieved)} chunks for query: '{query[:50]}...'")
    return retrieved[:top_k]


def generate_response(query: str, context_chunks: List[Tuple[str, str, float]]) -> str:
    """Generates a response using OpenAI API."""
    if not context_chunks:
        return "Извините, я не нашел информации по вашему запросу в учебных планах."

    context_text = "\n\n".join(
        [f"[{program}] {chunk}" for program, chunk, _ in context_chunks]
    )

    prompt = f"""
    Ты помощник абитуриента, который выбирает магистерскую программу в Университете ИТМО.
    Тебе даны фрагменты информации из описаний программ "Искусственный интеллект" (ai) и "AI-продукт" (ai_product).
    Отвечай ТОЛЬКО на основе предоставленного контекста. Если информации недостаточно, скажи "Информация в контексте недостаточна для ответа".
    Не придумывай факты. Не упоминай названия программ, если контекст не позволяет этого сделать однозначно.
    Отвечай на русском языке.

    Вопрос абитуриента: {query}

    Контекст:
    {context_text}

    Ответ:
    """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Ты полезный помощник для абитуриентов."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=500,
            temperature=0.2,
        )
        answer = response["choices"][0]["message"]["content"].strip()
        if (
            "Извините" not in answer
            and len(answer) < 20
            and not any(
                word in answer.lower()
                for word in [
                    "программа",
                    "учебный",
                    "план",
                    "курс",
                    "стипенди",
                    "партнер",
                    "проект",
                    "направлен",
                    "обучен",
                    "поступлени",
                    "кареер",
                ]
            )
        ):
            logger.warning(
                f"LLM response seems off-topic or too short: '{answer}' for query '{query}'"
            )
        return answer
    except Exception as e:
        logger.error(f"Error calling OpenAI API: {e}")
        return "Извините, произошла ошибка при генерации ответа."


# --- FastAPI Application ---
app = FastAPI(title="Master Program Chatbot")


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    user_query = request.message.strip()
    logger.info(f"Received query: '{user_query}'")

    if not user_query:
        return ChatResponse(response="Пожалуйста, задайте вопрос.")

    if not is_relevant_query(user_query):
        logger.info("Query classified as irrelevant.")
        return ChatResponse(
            response="Извините, я могу отвечать только на вопросы, связанные с поступлением и обучением в магистратурах ИТМО по ИИ и AI-продуктам."
        )

    relevant_chunks = retrieve_relevant_chunks(user_query, top_k=3)
    bot_response = generate_response(user_query, relevant_chunks)
    return ChatResponse(response=bot_response)


if __name__ == "__main__":
    logger.info("Initializing content and vector stores...")
    build_vector_stores()
    logger.info("Initialization complete.")
    uvicorn.run(app, host="0.0.0.0", port=8000)
