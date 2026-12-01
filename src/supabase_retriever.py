
from langchain_core.documents import Document

from src.config import embeddings
from src.supabase_client import supabase


VALID_CATEGORIES = {
    "patients",
    "doctors",
    "staff",
    "common"
}

ROLE_CATEGORIES = {
    "patient": ["patients", "common"],
    "doctor": ["doctors", "common"],
    "staff": ["staff", "common"],
    "nurse": ["staff", "common"],
    "admin": ["patients", "doctors", "staff", "common"],
    "guest": ["common"]
}


def resolve_allowed_categories(role, requested_categories):

    normalized_role = (role or "guest").strip().lower()

    role_allowed = ROLE_CATEGORIES.get(
        normalized_role,
        ["common"]
    )

    # If categories are omitted, use Common only.
    if requested_categories is None:
        return ["common"]

    requested = {
        str(category).strip().lower()
        for category in requested_categories
        if str(category).strip().lower() in VALID_CATEGORIES
    }

    # Intersect requested categories with role permissions.
    allowed = [
        category
        for category in role_allowed
        if category in requested
    ]

    return allowed or ["common"]


def retrieve_from_supabase(
    question,
    role="guest",
    allowed_categories=None,
    k=6
):

    categories = resolve_allowed_categories(
        role,
        allowed_categories
    )

    query_embedding = embeddings.embed_query(question)

    response = supabase.rpc(
        "match_rag_documents",
        {
            "query_embedding": query_embedding,
            "allowed_categories": categories,
            "match_count": k,
            "match_threshold": 0.2
        }
    ).execute()

    documents = []

    for item in response.data or []:

        documents.append(
            Document(
                page_content=item["content"],
                metadata={
                    "document_id": item["document_id"],
                    "document_name": item["file_name"],
                    "title": item["title"],
                    "category": item["category"],
                    "similarity": item["similarity"],
                    "chunk_index": item["chunk_index"]
                }
            )
        )

    return documents
