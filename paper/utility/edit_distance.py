"""Shared ordered edit alignment for evaluation records."""


def edit_alignment(reference, hypothesis, *, include_matches=False):
    """Return edits, Levenshtein distance, and reference length.

    Each item is a mapping with ``token`` and optional ``category`` fields.
    Exact matches cost zero; substitutions, insertions, and deletions cost one.
    Ties prefer a diagonal edit, then deletion, then insertion.
    Set ``include_matches`` to retain unchanged records in the returned path.
    """
    n, m = len(reference), len(hypothesis)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    steps = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0], steps[i][0] = i, "deletion"
    for j in range(1, m + 1):
        costs[0][j], steps[0][j] = j, "insertion"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1]["token"] == hypothesis[j - 1]["token"]
            choices = [
                (costs[i - 1][j - 1] + (0 if same else 1), "match" if same else "substitution", 0),
                (costs[i - 1][j] + 1, "deletion", 1),
                (costs[i][j - 1] + 1, "insertion", 2),
            ]
            costs[i][j], steps[i][j] = min(choices, key=lambda choice: (choice[0], choice[2]))[:2]

    edits, i, j = [], n, m
    while i or j:
        operation = steps[i][j]
        if operation in {"match", "substitution"}:
            gold, ocr = reference[i - 1], hypothesis[j - 1]
            if operation != "match" or include_matches:
                edits.append({
                    "operation": operation,
                    "category": gold.get("category") or ocr.get("category"),
                    "gold": gold["token"], "ocr": ocr["token"],
                    "gold_index": i - 1, "ocr_index": j - 1,
                })
            i -= 1
            j -= 1
        elif operation == "deletion":
            gold = reference[i - 1]
            edits.append({
                "operation": operation, "category": gold.get("category"),
                "gold": gold["token"], "ocr": None,
                "gold_index": i - 1, "ocr_index": None,
            })
            i -= 1
        else:
            ocr = hypothesis[j - 1]
            edits.append({
                "operation": "insertion", "category": ocr.get("category"),
                "gold": None, "ocr": ocr["token"],
                "gold_index": None, "ocr_index": j - 1,
            })
            j -= 1
    return list(reversed(edits)), costs[n][m], n
