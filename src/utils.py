# ============================================================
# Utility Functions
# ============================================================


def format_sources(results):
    """
    Format the sources returned by the retriever.

    Args:
        results: List of retrieved medical records.

    Returns:
        A formatted string containing unique sources.
    """

    if not results:
        return ""

    lines = ["\n\nSources:"]

    seen = set()

    for result in results:

        source = result.get("source", "Unknown source")
        url = result.get("url", "")

        key = (source, url)

        if key in seen:
            continue

        seen.add(key)

        lines.append(f"- {source}: {url}")

    return "\n".join(lines)