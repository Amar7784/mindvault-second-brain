"""Small, dependency-free text helpers shared by BM25, TF-IDF, the reranker and the extractive answerer."""
import re

STOP_WORDS = set(
    """a an the and or of to in on for with is are was were be been it its this that these those
    what which who whom how when where why do does did can could should would will i you we they my
    your our their me us them about from at by as if not no any all some there here than then so
    please tell know get much many has have had into out up long
    anyone anything someone something everyone everything""".split()
)

# A tiny synonym list for the offline mode, so "cost" can find "price". With semantic embeddings
# (EMBEDDING_PROVIDER=fastembed, gemini or openai) the vector search covers this on its own.
SYNONYMS = {
    "cost": ["price", "pricing", "fee"],
    "price": ["cost", "pricing", "fee"],
    "cheap": ["price"],
    "cancel": ["cancellation"],
    "leave": ["depart", "departure"],
    "depart": ["leave"],
    "own": ["owner"],
    "owner": ["own"],
    "responsible": ["owner"],
    "bag": ["baggage", "luggage"],
    "luggage": ["bag", "baggage"],
    "start": ["begin", "launch"],
    "launch": ["start", "release"],
    "release": ["launch", "ship"],
    "recommend": ["tip", "best"],
    "suggest": ["tip", "recommend"],
    "deadline": ["target", "due"],
    "hotel": ["guesthouse", "stay", "room"],
    "land": ["arrive", "arrival"],
    "arrive": ["land", "arrival"],
    "guesthouse": ["hotel"],
    "due": ["target", "deadline"],
}


def stem(word: str) -> str:
    """Very light stemming: plans -> plan, policies -> policy, refunded -> refund, pricing/price -> pric."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "es" and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
                continue
            word = word[: -len(suffix)] + repl
            break
    if word.endswith("e") and len(word) > 3 and not word[-2].isdigit():
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP_WORDS and (len(w) > 1 or w.isdigit())]


_SYN_STEMMED = {stem(k): {stem(w) for w in v} for k, v in SYNONYMS.items()}


def synonyms(term: str) -> set[str]:
    """Stemmed synonyms of a stemmed term."""
    return _SYN_STEMMED.get(term, set())


def expand_query(query: str) -> str:
    """Add synonyms to a search query (for BM25 and TF-IDF)."""
    base = set(tokenize(query))
    extra = sorted({s for t in base for s in synonyms(t)} - base)
    return f"{query} {' '.join(extra)}" if extra else query
