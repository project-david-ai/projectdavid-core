# src/api/entities_api/platform_tools/definitions/perform_web_search.py
from copy import deepcopy

perform_web_search = {
    "type": "function",
    "function": {
        "name": "perform_web_search",
        "description": "Performs a global web search (SERP) to find URLs when you do not have a specific link to visit. Returns a list of relevant search results (Titles + URLs). You must subsequently call 'read_web_page' on the most relevant results to get the actual content.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The natural language search query (e.g., 'latest AI news', 'who is the CEO of Anthropic', 'Python 3.12 release date').",
                },
            },
            "required": ["query"],
        },
    },
}

# Research retains its original text-only discovery schema.
perform_web_search_text = deepcopy(perform_web_search)
perform_web_search["function"]["description"] = (
    "Discover relevant web pages, images or videos. Defaults to text search. "
    "For text search, subsequently read the most relevant source pages. "
    "Media-only requests do not require reading source pages. "
    "For mixed searches, verify factual text claims using the text sources."
)
perform_web_search["function"]["parameters"]["properties"]["content_types"] = {
    "type": "array",
    "items": {"type": "string", "enum": ["text", "image", "video"]},
    "minItems": 1,
    "maxItems": 3,
    "uniqueItems": True,
    "description": "Omit for text only. Use image or video for explicit media "
    "requests or alongside text when visual context materially helps.",
}
perform_web_search["function"]["parameters"]["properties"]["count"] = {
    "type": "integer",
    "minimum": 1,
    "maximum": 6,
    "description": "Maximum results per requested media category; defaults to 3. "
    "Use the requested quantity (e.g. 1 for one video). Use separate calls for "
    "different quantities. Does not change text search.",
}
