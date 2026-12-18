"""Refresh only the matching experiment blocks in the single-file topic report."""
from pathlib import Path
import re


def experiment_blocks(round_number, section):
    body = section.split("</h2>", 1)[1].strip().removesuffix("</section>").strip()
    if round_number == 6:
        return {"long-matrix": body}

    content, sources = body.rsplit('<div class="links">', 1)
    links = '<div class="links">' + sources
    if round_number == 5:
        blocks = re.split(r'<article class="round">|</article>', content)
        intro, static, _, packing, _, selection, _, window, matrix = blocks
        return {"short-matrix": intro + matrix + links, "static": static,
                "packing": packing, "selection": selection, "window": window}

    if round_number == 7:
        intro, content = content.split("<h3>写入量化缓存的成本</h3>")
        decode, state = content.split("<h3>多轮工具结果中哪些状态值得保留</h3>")
        return {"setup7": intro + links, "long-decode": decode, "state-window": state}

    if round_number == 8:
        intro, profile, capacity, queries, state = re.split(r"<h3>[1-4] · [^<]+</h3>", content)
        return {"setup8": intro + links, "update-profile": profile,
                "capacity": capacity, "query-selection": queries, "state-version": state}

    raise ValueError(f"Unknown round {round_number}")


def update_overview(path: Path, round_number: int, section: str):
    document = path.read_text()
    for name, body in experiment_blocks(round_number, section).items():
        start = f"<!-- experiment {name} -->"
        end = f"<!-- /experiment {name} -->"
        if document.count(start) != 1 or document.count(end) != 1:
            raise ValueError(f"Expected one block for {name} in {path}")
        left, middle = document.split(start)
        _, right = middle.split(end)
        document = left + start + "\n" + body.strip() + "\n" + end + right
    path.write_text(document)
