"""Multigrain agent prompts."""

from __future__ import annotations


MODES = {"fine_only", "coarse_only", "multi"}


RETRY_PROMPT = "Invalid tool arguments. Call an available tool with valid JSON arguments."


SEARCH_RETRY_PROMPT = "Invalid search arguments. Provide search as a list of [node ID, k] pairs."


PREDICTION_RETRY_PROMPT = "Invalid prediction. Select a valid candidate class."


MODE_STRATEGIES = {
    "fine_only": (
        "Use the target node's text as the primary evidence. Neighboring nodes provide supplementary "
        "evidence and may have different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, search the fine-grained "
        "graph for additional evidence.\n\n"
        "Reassess the available evidence after each search. Predict as soon as the evidence is sufficient."
    ),
    "coarse_only": (
        "Use the target node's text as the primary evidence. Communities provide supplementary evidence "
        "and may contain different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, search the coarse-grained "
        "graph for additional evidence.\n\n"
        "Reassess the available evidence after each search. Predict as soon as the evidence is sufficient."
    ),
    "multi": (
        "Use the target node's text as the primary evidence. Other nodes provide supplementary evidence and may have "
        "different topics from the target node.\n\n"
        "If the available evidence is sufficient, predict directly. Otherwise, first retrieve the neighbors of "
        "the target coarse-grained node using search_neighbors, provided that it has neighbors. After this "
        "initial coarse-grained search, freely choose subsequent search operations according to the available evidence.\n\n"
        "Reassess the available evidence after each search. If further coarse-grained searches are unlikely to "
        "provide useful evidence, explore the fine-grained graph.\n\n"
        "Search fine-grained neighbors to obtain local evidence along the original graph structure. Expand other "
        "relevant coarse-grained nodes to obtain detailed member-level evidence from their communities.\n\n"
        "Do not expand the target node's own coarse-grained node.\n\n"
        "Fine-grained neighbor searches and community expansions share a limited fine-grained query budget. Use them "
        "selectively.\n\n"
        "Predict as soon as the available evidence is sufficient."
    ),
}


def system_prompt(classes, mode):
    labels = "\n".join(f"{row['class_id']}: {row['name']}" for row in classes)
    return (
        "Your task is to classify the target node into one of the candidate classes.\n\n"
        f"{MODE_STRATEGIES[mode]}\n\n"
        "Each [node ID, k] pair represents one source query. "
        "Either search for additional evidence or submit a prediction in each round, not both. "
        "Query each source only once per operation. Already seen nodes count toward k.\n\n"
        "Provide a brief reason in English for each action.\n\n"
        f"Candidate classes:\n{labels}"
    )


def retry_prompt(code):
    if code in ("INVALID_SEARCH", "REPEATED_INVALID_ACTION"):
        return SEARCH_RETRY_PROMPT
    if code in ("INVALID_PREDICTION", "CONFLICTING_PREDICTIONS"):
        return PREDICTION_RETRY_PROMPT
    return RETRY_PROMPT
