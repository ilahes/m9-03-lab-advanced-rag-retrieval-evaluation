import json
import os
import re
import time
from pathlib import Path

from google import genai
from google.genai.errors import ClientError, ServerError
from rank_bm25 import BM25Okapi

from rag_pipeline import (
    KNOWLEDGE_BASE_PATH,
    build_rag_prompt,
    build_vector_store,
    embed_passages,
    embed_query,
    generate_answer,
    load_knowledge_base,
    retrieve_passages,
)


EVAL_SET_PATH = Path("eval_set.json")
EVAL_RESULTS_PATH = Path("eval_results.md")

TOP_K = 3
CANDIDATE_K = 8
RRF_K = 60

# Five questions use 15 generation requests:
# 5 baseline answers
# 5 hybrid answers
# 5 combined faithfulness judge requests
REQUEST_DELAY_SECONDS = 5
RATE_LIMIT_WAIT_SECONDS = 65
SERVER_WAIT_SECONDS = 45
MAX_ATTEMPTS = 8


def load_eval_set(path: Path) -> list[dict]:
    """Load and validate evaluation questions."""

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        items = json.load(file)

    if not isinstance(items, list) or not items:
        raise ValueError(
            "eval_set.json must contain a non-empty list."
        )

    for item in items:
        if not item.get("question"):
            raise ValueError(
                "Each eval item needs a question."
            )

        if not item.get("expected_id"):
            raise ValueError(
                "Each eval item needs an expected_id."
            )

    return items


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25.

    The expression keeps exact terms such as
    0x80070005 as one token.
    """

    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


def build_bm25_index(
    passages: list[dict],
) -> BM25Okapi:
    """Build a BM25 index."""

    tokenized_passages = [
        tokenize(passage["text"])
        for passage in passages
    ]

    return BM25Okapi(
        tokenized_passages
    )


def retrieve_bm25_passages(
    bm25: BM25Okapi,
    passages: list[dict],
    question: str,
    top_k: int = CANDIDATE_K,
) -> list[dict]:
    """Retrieve passages with BM25 keyword search."""

    query_tokens = tokenize(
        question
    )

    if not query_tokens:
        return []

    scores = bm25.get_scores(
        query_tokens
    )

    ranked_indices = sorted(
        range(len(passages)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for index in ranked_indices:
        score = float(
            scores[index]
        )

        if score <= 0:
            continue

        passage = passages[index]

        results.append(
            {
                "id": passage["id"],
                "source": passage["source"],
                "text": passage["text"],
                "bm25_score": score,
            }
        )

        if len(results) >= top_k:
            break

    return results


def retrieve_hybrid_passages(
    collection,
    bm25: BM25Okapi,
    passages: list[dict],
    query_embedding: list[float],
    question: str,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> list[dict]:
    """
    Combine dense and BM25 rankings using
    Reciprocal Rank Fusion.
    """

    candidate_k = min(
        candidate_k,
        len(passages),
    )

    dense_results = retrieve_passages(
        collection,
        query_embedding,
        top_k=candidate_k,
    )

    bm25_results = retrieve_bm25_passages(
        bm25,
        passages,
        question,
        top_k=candidate_k,
    )

    rrf_scores: dict[str, float] = {}

    for rank, passage in enumerate(
        dense_results,
        start=1,
    ):
        passage_id = passage["id"]

        rrf_scores[passage_id] = (
            rrf_scores.get(
                passage_id,
                0.0,
            )
            + 1.0 / (RRF_K + rank)
        )

    for rank, passage in enumerate(
        bm25_results,
        start=1,
    ):
        passage_id = passage["id"]

        rrf_scores[passage_id] = (
            rrf_scores.get(
                passage_id,
                0.0,
            )
            + 1.0 / (RRF_K + rank)
        )

    passage_lookup = {
        passage["id"]: passage
        for passage in passages
    }

    ranked_ids = sorted(
        rrf_scores,
        key=lambda passage_id: rrf_scores[
            passage_id
        ],
        reverse=True,
    )[:top_k]

    hybrid_results = []

    for passage_id in ranked_ids:
        passage = passage_lookup[
            passage_id
        ]

        hybrid_results.append(
            {
                "id": passage["id"],
                "source": passage["source"],
                "text": passage["text"],
                "rrf_score": rrf_scores[
                    passage_id
                ],
            }
        )

    return hybrid_results


def passage_ids(
    results: list[dict],
) -> list[str]:
    """Return passage IDs."""

    return [
        passage["id"]
        for passage in results
    ]


def is_hit(
    results: list[dict],
    expected_id: str,
) -> bool:
    """Check whether expected passage was retrieved."""

    return expected_id in passage_ids(
        results
    )


def format_context(
    results: list[dict],
) -> str:
    """Format passages for the LLM judge."""

    sections = []

    for passage in results:
        sections.append(
            f"[{passage['id']} | "
            f"{passage['source']}]\n"
            f"{passage['text']}"
        )

    return "\n\n".join(
        sections
    )


def generate_with_retry(
    client: genai.Client,
    prompt: str,
) -> str:
    """Generate text and retry temporary API errors."""

    for attempt in range(
        1,
        MAX_ATTEMPTS + 1,
    ):
        if REQUEST_DELAY_SECONDS:
            print(
                f"Waiting {REQUEST_DELAY_SECONDS} "
                "seconds before the next generation "
                "request..."
            )

            time.sleep(
                REQUEST_DELAY_SECONDS
            )

        try:
            return generate_answer(
                client,
                prompt,
            )

        except (
            ClientError,
            ServerError,
        ) as error:
            error_text = str(
                error
            )

            status_code = getattr(
                error,
                "status_code",
                None,
            )

            daily_limit_reached = (
                "GenerateRequestsPerDay"
                in error_text
                or "requests per day"
                in error_text.lower()
            )

            if daily_limit_reached:
                raise RuntimeError(
                    "This Google project's daily quota "
                    "is exhausted. Use a key from a "
                    "different Google project or wait "
                    "for the quota reset."
                ) from error

            rate_limit_error = (
                status_code == 429
                or "429" in error_text
                or "RESOURCE_EXHAUSTED"
                in error_text
            )

            temporary_server_error = (
                status_code in {
                    500,
                    502,
                    503,
                    504,
                }
                or "503" in error_text
                or "UNAVAILABLE" in error_text
                or "high demand"
                in error_text.lower()
            )

            if not (
                rate_limit_error
                or temporary_server_error
            ):
                raise

            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    "Gemini failed after "
                    f"{MAX_ATTEMPTS} attempts."
                ) from error

            if rate_limit_error:
                wait_seconds = (
                    RATE_LIMIT_WAIT_SECONDS
                )

                reason = (
                    "rate limit reached"
                )

            else:
                wait_seconds = (
                    SERVER_WAIT_SECONDS
                )

                reason = (
                    "temporarily unavailable"
                )

            print(
                f"\nGemini {reason}. "
                f"Waiting {wait_seconds} seconds "
                f"before retry {attempt + 1}/"
                f"{MAX_ATTEMPTS}..."
            )

            time.sleep(
                wait_seconds
            )

    raise RuntimeError(
        "Generation failed unexpectedly."
    )


def parse_json_object(
    text: str,
) -> dict:
    """Parse JSON returned by the faithfulness judge."""

    cleaned_text = (
        text.strip()
        .replace(
            "```json",
            "",
        )
        .replace(
            "```JSON",
            "",
        )
        .replace(
            "```",
            "",
        )
        .strip()
    )

    try:
        result = json.loads(
            cleaned_text
        )

    except json.JSONDecodeError:
        match = re.search(
            r"\{.*\}",
            cleaned_text,
            re.DOTALL,
        )

        if not match:
            raise RuntimeError(
                "Judge returned no JSON object: "
                f"{text}"
            )

        try:
            result = json.loads(
                match.group(0)
            )

        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Judge returned invalid JSON: "
                f"{text}"
            ) from error

    if not isinstance(
        result,
        dict,
    ):
        raise RuntimeError(
            "Judge response must be a JSON object."
        )

    return result


def judge_both_faithfulness(
    client: genai.Client,
    question: str,
    baseline_results: list[dict],
    baseline_answer: str,
    hybrid_results: list[dict],
    hybrid_answer: str,
) -> tuple[bool, bool]:
    """
    Judge baseline and hybrid answers
    using one Gemini request.
    """

    baseline_context = format_context(
        baseline_results
    )

    hybrid_context = format_context(
        hybrid_results
    )

    judge_prompt = f"""
You are evaluating two RAG answers for faithfulness.

For each answer, decide whether every factual claim is
fully supported by that answer's own retrieved context.

Rules:
1. Do not use outside knowledge.
2. Return YES only if every factual claim is supported.
3. Return NO if an answer invents, changes, or adds facts.
4. Ignore writing style and citation formatting.
5. Return exactly one valid JSON object:
{{"baseline": "YES", "hybrid": "YES"}}

QUESTION:
{question}

BASELINE CONTEXT:
{baseline_context}

BASELINE ANSWER:
{baseline_answer}

HYBRID CONTEXT:
{hybrid_context}

HYBRID ANSWER:
{hybrid_answer}
""".strip()

    verdict_text = generate_with_retry(
        client,
        judge_prompt,
    )

    verdict = parse_json_object(
        verdict_text
    )

    baseline_verdict = str(
        verdict.get(
            "baseline",
            "",
        )
    ).strip().upper()

    hybrid_verdict = str(
        verdict.get(
            "hybrid",
            "",
        )
    ).strip().upper()

    if baseline_verdict not in {
        "YES",
        "NO",
    }:
        raise RuntimeError(
            "Invalid baseline verdict: "
            f"{baseline_verdict}"
        )

    if hybrid_verdict not in {
        "YES",
        "NO",
    }:
        raise RuntimeError(
            "Invalid hybrid verdict: "
            f"{hybrid_verdict}"
        )

    return (
        baseline_verdict == "YES",
        hybrid_verdict == "YES",
    )


def percentage(
    count: int,
    total: int,
) -> float:
    """Convert a count into a percentage."""

    if total == 0:
        return 0.0

    return (
        count / total
    ) * 100


def conclusion_text(
    baseline_hit_rate: float,
    hybrid_hit_rate: float,
    baseline_faith_rate: float,
    hybrid_faith_rate: float,
) -> str:
    """Create a conclusion from measured scores."""

    hit_change = (
        hybrid_hit_rate
        - baseline_hit_rate
    )

    faith_change = (
        hybrid_faith_rate
        - baseline_faith_rate
    )

    if (
        hit_change > 0
        and faith_change >= 0
    ):
        return (
            "Hybrid retrieval improved retrieval hit "
            "rate without reducing faithfulness. "
            "The evidence supports the hybrid setup "
            "for this evaluation set."
        )

    if (
        faith_change > 0
        and hit_change >= 0
    ):
        return (
            "Hybrid retrieval improved faithfulness "
            "without reducing retrieval hit rate. "
            "The evidence supports the upgraded setup."
        )

    if (
        hit_change == 0
        and faith_change == 0
    ):
        return (
            "The hybrid upgrade produced a flat result "
            "on this small evaluation set. Both setups "
            "received the same hit-rate and faithfulness "
            "scores, so the measurements do not show "
            "an improvement."
        )

    if (
        hit_change < 0
        or faith_change < 0
    ):
        return (
            "The hybrid setup reduced at least one "
            "measured metric. The evidence does not "
            "support claiming an improvement."
        )

    return (
        "The metrics moved in different directions. "
        "A larger evaluation set is needed before "
        "choosing one setup."
    )


def write_results(
    details: list[dict],
    baseline_hits: int,
    hybrid_hits: int,
    baseline_faithful: int,
    hybrid_faithful: int,
) -> None:
    """Write eval_results.md."""

    total = len(
        details
    )

    baseline_hit_rate = percentage(
        baseline_hits,
        total,
    )

    hybrid_hit_rate = percentage(
        hybrid_hits,
        total,
    )

    baseline_faith_rate = percentage(
        baseline_faithful,
        total,
    )

    hybrid_faith_rate = percentage(
        hybrid_faithful,
        total,
    )

    lines = [
        "# RAG Retrieval Evaluation Results",
        "",
        "## Evaluation setup",
        "",
        (
            "The baseline uses dense embedding "
            "retrieval. The upgraded system combines "
            "dense retrieval and BM25 keyword retrieval "
            "with Reciprocal Rank Fusion."
        ),
        "",
        "## Summary",
        "",
        (
            "| Setup | Retrieval hit rate "
            "| Faithfulness |"
        ),
        "|---|---:|---:|",
        (
            "| Baseline dense retrieval | "
            f"{baseline_hits}/{total} "
            f"({baseline_hit_rate:.0f}%) | "
            f"{baseline_faithful}/{total} "
            f"({baseline_faith_rate:.0f}%) |"
        ),
        (
            "| Hybrid dense + BM25 | "
            f"{hybrid_hits}/{total} "
            f"({hybrid_hit_rate:.0f}%) | "
            f"{hybrid_faithful}/{total} "
            f"({hybrid_faith_rate:.0f}%) |"
        ),
        "",
        "## Per-question results",
        "",
        (
            "| Question | Expected | Baseline retrieved "
            "| Baseline hit | Baseline faithful "
            "| Hybrid retrieved | Hybrid hit "
            "| Hybrid faithful |"
        ),
        (
            "|---|---|---|---:|---:|---|---:|---:|"
        ),
    ]

    for item in details:
        question = (
            item["question"]
            .replace(
                "|",
                r"\|",
            )
            .replace(
                "\n",
                " ",
            )
        )

        baseline_ids = ", ".join(
            item["baseline_ids"]
        )

        hybrid_ids = ", ".join(
            item["hybrid_ids"]
        )

        lines.append(
            f"| {question} "
            f"| {item['expected_id']} "
            f"| {baseline_ids} "
            f"| {'Yes' if item['baseline_hit'] else 'No'} "
            f"| {'Yes' if item['baseline_faithful'] else 'No'} "
            f"| {hybrid_ids} "
            f"| {'Yes' if item['hybrid_hit'] else 'No'} "
            f"| {'Yes' if item['hybrid_faithful'] else 'No'} |"
        )

    conclusion = conclusion_text(
        baseline_hit_rate,
        hybrid_hit_rate,
        baseline_faith_rate,
        hybrid_faith_rate,
    )

    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            conclusion,
            "",
        ]
    )

    EVAL_RESULTS_PATH.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def main() -> None:
    """Run baseline and hybrid RAG evaluation."""

    api_key = os.getenv(
        "GOOGLE_API_KEY"
    )

    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY is not set "
            "in the terminal."
        )

    client = genai.Client(
        api_key=api_key,
    )

    passages = load_knowledge_base(
        KNOWLEDGE_BASE_PATH
    )

    eval_items = load_eval_set(
        EVAL_SET_PATH
    )

    print(
        f"Loaded {len(passages)} passages."
    )

    print(
        f"Loaded {len(eval_items)} "
        "evaluation questions."
    )

    embeddings = embed_passages(
        client,
        passages,
    )

    collection = build_vector_store(
        passages,
        embeddings,
    )

    bm25 = build_bm25_index(
        passages
    )

    baseline_hits = 0
    hybrid_hits = 0

    baseline_faithful_count = 0
    hybrid_faithful_count = 0

    details = []

    for number, item in enumerate(
        eval_items,
        start=1,
    ):
        question = item[
            "question"
        ]

        expected_id = item[
            "expected_id"
        ]

        print(
            "\n" + "=" * 80
        )

        print(
            f"QUESTION {number}: {question}"
        )

        print(
            f"EXPECTED PASSAGE: {expected_id}"
        )

        query_embedding = embed_query(
            client,
            question,
        )

        baseline_results = retrieve_passages(
            collection,
            query_embedding,
            top_k=TOP_K,
        )

        hybrid_results = retrieve_hybrid_passages(
            collection,
            bm25,
            passages,
            query_embedding,
            question,
            top_k=TOP_K,
        )

        baseline_hit = is_hit(
            baseline_results,
            expected_id,
        )

        hybrid_hit = is_hit(
            hybrid_results,
            expected_id,
        )

        baseline_hits += int(
            baseline_hit
        )

        hybrid_hits += int(
            hybrid_hit
        )

        print(
            "BASELINE RETRIEVAL:",
            passage_ids(
                baseline_results
            ),
            f"Hit: {'YES' if baseline_hit else 'NO'}",
        )

        print(
            "HYBRID RETRIEVAL:",
            passage_ids(
                hybrid_results
            ),
            f"Hit: {'YES' if hybrid_hit else 'NO'}",
        )

        baseline_prompt = build_rag_prompt(
            question,
            baseline_results,
        )

        print(
            "\nGenerating baseline answer..."
        )

        baseline_answer = generate_with_retry(
            client,
            baseline_prompt,
        )

        hybrid_prompt = build_rag_prompt(
            question,
            hybrid_results,
        )

        print(
            "Generating hybrid answer..."
        )

        hybrid_answer = generate_with_retry(
            client,
            hybrid_prompt,
        )

        print(
            "Judging both answers for "
            "faithfulness..."
        )

        (
            baseline_faithful,
            hybrid_faithful,
        ) = judge_both_faithfulness(
            client,
            question,
            baseline_results,
            baseline_answer,
            hybrid_results,
            hybrid_answer,
        )

        baseline_faithful_count += int(
            baseline_faithful
        )

        hybrid_faithful_count += int(
            hybrid_faithful
        )

        print(
            "\nBASELINE ANSWER:"
        )

        print(
            baseline_answer
        )

        print(
            "Baseline faithful:",
            (
                "YES"
                if baseline_faithful
                else "NO"
            ),
        )

        print(
            "\nHYBRID ANSWER:"
        )

        print(
            hybrid_answer
        )

        print(
            "Hybrid faithful:",
            (
                "YES"
                if hybrid_faithful
                else "NO"
            ),
        )

        details.append(
            {
                "question": question,
                "expected_id": expected_id,
                "baseline_ids": passage_ids(
                    baseline_results
                ),
                "hybrid_ids": passage_ids(
                    hybrid_results
                ),
                "baseline_hit": baseline_hit,
                "hybrid_hit": hybrid_hit,
                "baseline_faithful": (
                    baseline_faithful
                ),
                "hybrid_faithful": (
                    hybrid_faithful
                ),
            }
        )

    total = len(
        eval_items
    )

    baseline_hit_rate = percentage(
        baseline_hits,
        total,
    )

    hybrid_hit_rate = percentage(
        hybrid_hits,
        total,
    )

    baseline_faith_rate = percentage(
        baseline_faithful_count,
        total,
    )

    hybrid_faith_rate = percentage(
        hybrid_faithful_count,
        total,
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "FINAL EVALUATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Baseline retrieval hit rate: "
        f"{baseline_hits}/{total} "
        f"({baseline_hit_rate:.0f}%)"
    )

    print(
        "Hybrid retrieval hit rate: "
        f"{hybrid_hits}/{total} "
        f"({hybrid_hit_rate:.0f}%)"
    )

    print(
        "Baseline faithfulness: "
        f"{baseline_faithful_count}/{total} "
        f"({baseline_faith_rate:.0f}%)"
    )

    print(
        "Hybrid faithfulness: "
        f"{hybrid_faithful_count}/{total} "
        f"({hybrid_faith_rate:.0f}%)"
    )

    write_results(
        details,
        baseline_hits,
        hybrid_hits,
        baseline_faithful_count,
        hybrid_faithful_count,
    )

    print(
        f"\nSaved evaluation report to "
        f"{EVAL_RESULTS_PATH}."
    )


if __name__ == "__main__":
    main()
