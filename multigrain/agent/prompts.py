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
        "Use the target node's text as the primary evidence. Other nodes provide supplementary evidence "
        "and may have different topics from the target node.\n\n"
        "Predict directly if the available evidence is sufficient.\n\n"
        "Use the coarse-grained graph to explore relevant semantic regions efficiently.\n\n"
        "Search fine-grained neighbors to obtain local evidence along the original graph structure. "
        "Expand other relevant communities to obtain detailed member-level evidence, including evidence "
        "from more distant regions of the graph.\n\n"
        "The target node's own community summary is already provided. Do not expand that community. "
        "Use fine-grained neighbor search when additional local evidence is needed.\n\n"
        "Fine-grained neighbor searches and community expansions share a limited fine-grained query budget. "
        "Use them selectively when additional detailed evidence is likely to improve the classification.\n\n"
        "Reassess the available evidence after each search and predict as soon as it is sufficient."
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
