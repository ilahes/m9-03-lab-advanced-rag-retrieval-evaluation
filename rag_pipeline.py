import json
import os
from pathlib import Path

import chromadb
from google import genai
from google.genai import types


KNOWLEDGE_BASE_PATH = Path("knowledge_base.json")

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.1-flash-lite"

COLLECTION_NAME = "company_knowledge_base"

TEST_QUESTIONS = [
    "How long do I have to get a full refund?",
    "How do I reset my password?",
    "What is the company's stock price today?",
]


def load_knowledge_base(file_path: Path) -> list[dict]:
    """Load passages from the knowledge-base JSON file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Knowledge-base file was not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:
        passages = json.load(file)

    if not passages:
        raise ValueError("The knowledge base is empty.")

    return passages


def embed_passages(
    client: genai.Client,
    passages: list[dict],
) -> list[list[float]]:
    """Create a document embedding for every passage."""

    passage_texts = [
        passage["text"]
        for passage in passages
    ]

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=passage_texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
        ),
    )

    if not response.embeddings:
        raise RuntimeError(
            "The embedding API returned no passage embeddings."
        )

    if len(response.embeddings) != len(passages):
        raise RuntimeError(
            "The number of embeddings does not match "
            "the number of passages."
        )

    return [
        embedding.values
        for embedding in response.embeddings
    ]


def build_vector_store(
    passages: list[dict],
    embeddings: list[list[float]],
):
    """Create a Chroma collection and store all passages."""

    chroma_client = chromadb.Client()

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine",
            }
        },
    )

    collection.add(
        ids=[
            passage["id"]
            for passage in passages
        ],
        documents=[
            passage["text"]
            for passage in passages
        ],
        metadatas=[
            {
                "source": passage["source"],
            }
            for passage in passages
        ],
        embeddings=embeddings,
    )

    return collection


def embed_query(
    client: genai.Client,
    question: str,
) -> list[float]:
    """Create a query embedding for a user question."""

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
        ),
    )

    if not response.embeddings:
        raise RuntimeError(
            "The embedding API returned no query embedding."
        )

    return response.embeddings[0].values


def retrieve_passages(
    collection,
    query_embedding: list[float],
    top_k: int = 3,
) -> list[dict]:
    """Retrieve the top-k nearest passages from Chroma."""

    query_result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    ids = query_result["ids"][0]
    documents = query_result["documents"][0]
    metadatas = query_result["metadatas"][0]
    distances = query_result["distances"][0]

    retrieved_passages = []

    for passage_id, document, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        retrieved_passages.append(
            {
                "id": passage_id,
                "source": metadata["source"],
                "text": document,
                "distance": distance,
            }
        )

    return retrieved_passages


def build_rag_prompt(
    question: str,
    retrieved_passages: list[dict],
) -> str:
    """Build a grounded prompt using the retrieved passages."""

    context_sections = []

    for passage in retrieved_passages:
        context_sections.append(
            f"[{passage['id']} | {passage['source']}]\n"
            f"{passage['text']}"
        )

    context = "\n\n".join(context_sections)

    return f"""
You are a question-answering assistant.

Answer the question using ONLY the retrieved context below.

Rules:
1. Do not use outside knowledge.
2. If the context does not contain the answer, respond exactly:
   I don't know based on the provided knowledge base.
3. Cite factual information using this format:
   [source: filename]
4. Only cite a source that directly supports the answer.
5. Keep the answer concise and clear.

RETRIEVED CONTEXT:

{context}

QUESTION:
{question}

ANSWER:
""".strip()


def generate_answer(
    client: genai.Client,
    prompt: str,
) -> str:
    """Generate a grounded answer from the augmented prompt."""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
        ),
    )

    if not response.text:
        raise RuntimeError(
            "The generation API returned no answer."
        )

    return response.text.strip()


def print_retrieved_passages(
    question: str,
    passages: list[dict],
) -> None:
    """Print the passages retrieved for a question."""

    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    print("=" * 80)

    print("\nRETRIEVED PASSAGES:")

    for rank, passage in enumerate(
        passages,
        start=1,
    ):
        print(
            f"\n{rank}. {passage['id']} "
            f"({passage['source']})"
        )
        print(
            f"Distance: {passage['distance']:.4f}"
        )
        print(
            f"Text: {passage['text']}"
        )


def print_final_answer(answer: str) -> None:
    """Print the final generated answer."""

    print("\nFINAL ANSWER:")
    print(answer)


def main() -> None:
    """Run the complete RAG pipeline."""

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set in the terminal."
        )

    client = genai.Client(
        api_key=api_key,
    )

    # --------------------------------------------------
    # OFFLINE INDEXING PATH
    # load -> chunk -> embed -> store
    # --------------------------------------------------

    passages = load_knowledge_base(
        KNOWLEDGE_BASE_PATH
    )

    print(
        f"Loaded {len(passages)} passages."
    )

    # The JSON entries are already small, focused passages.
    # Therefore, extra chunking is not needed for this lab.
    embeddings = embed_passages(
        client,
        passages,
    )

    print(
        f"Created {len(embeddings)} "
        "passage embeddings."
    )

    collection = build_vector_store(
        passages,
        embeddings,
    )

    print(
        f"Indexed {collection.count()} "
        "passages in Chroma."
    )

    # --------------------------------------------------
    # LIVE QUERY PATH
    # embed query -> retrieve -> augment -> generate
    # --------------------------------------------------

    for question in TEST_QUESTIONS:
        query_embedding = embed_query(
            client,
            question,
        )

        retrieved_passages = retrieve_passages(
            collection,
            query_embedding,
            top_k=3,
        )

        print_retrieved_passages(
            question,
            retrieved_passages,
        )

        prompt = build_rag_prompt(
            question,
            retrieved_passages,
        )

        answer = generate_answer(
            client,
            prompt,
        )

        print_final_answer(answer)


if __name__ == "__main__":
    main()

