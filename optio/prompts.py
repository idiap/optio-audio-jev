# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute
# SPDX-FileContributor: Sergio Burdisso <sergio.burdisso@idiap.ch>
# SPDX-License-Identifier: Apache-2.0

"""Question serialization: a decision question (manifest row) -> the text placed after the audio in the chat
prompt. Qwen-Audio-Jev gives no template, so these are ours (paper, Appendix "Prompts and serialisation").

Two styles:
  "optio"  every option on its own line, "#k: text [OPT]" (layout "inline", the released models), plus a task
           line. yes/no = the options "no", "yes"; rating = one option per level, labelled from the criteria.
           Layout "grouped" (all option texts, then one "#k: [OPT]" line per option) is the alternative we
           compared during development.
  "jev"    the Jev head's prompt: options as "(k) text"; yes/no and rating questions in plain text.
The prompt text is part of the model: a released model must be queried with the style and layout it was
trained with (stored in its readout_config.json).
"""
OPT_MARK = "[OPT]"
STYLES = ("optio", "jev")
LAYOUTS = ("inline", "grouped")


def score_level_texts(k, criteria=None):
    """Level texts from "0 = bad, 1 = poor, ..." criteria; levels without a label keep their number."""
    lab = {}
    for part in (criteria or "").split(","):
        if "=" in part:
            i, t = part.split("=", 1)
            if i.strip().isdigit():
                lab[int(i)] = t.strip()
    return [lab.get(i, str(i)) for i in range(k)]


def optio_text(task, question, texts, instruction, layout="inline"):
    lines = [f"Question: {question}", f"Task: {task}", "Options:"]
    if layout == "inline":
        lines += [f"#{i}: {t} {OPT_MARK}" for i, t in enumerate(texts)]
        lines.append(instruction)
    else:
        lines += [f"#{i}: {t}" for i, t in enumerate(texts)]
        lines.append(instruction)
        lines += [f"#{i}: {OPT_MARK}" for i in range(len(texts))]
    return "\n".join(lines)


def jev_text(row, candidates):
    p, q = row["primitive"], row["question"]
    if p == "choice":
        lines = [f"Question: {q}", "Options:"] + [f"({i}) {c}" for i, c in enumerate(candidates)]
        lines.append("Select the single best option.")
        return "\n".join(lines)
    if p == "noul":
        tm = row.get("true_meaning")
        tail = f" (true means: {tm})" if tm else ""
        return f"Question: {q}\nAnswer true or false{tail}."
    k = int(row["levels"])
    crit = row.get("criteria") or f"0 is the lowest and {k - 1} is the highest"
    return f"Question: {q}\nRate on an ordinal scale from 0 to {k - 1}, where {crit}."


def serialize(row, candidates=None, style="optio", layout="inline"):
    """row: manifest row (primitive, question, candidates / true_meaning / levels + criteria).
    candidates: the (possibly permuted) Choice options to show; default row["candidates"]."""
    assert style in STYLES and layout in LAYOUTS, (style, layout)
    p = row["primitive"]
    if p not in ("choice", "noul", "score"):
        raise ValueError(p)
    if p == "choice":
        candidates = candidates if candidates is not None else row["candidates"]
    if style == "jev":
        return jev_text(row, candidates)
    if p == "choice":
        return optio_text("choice", row["question"], candidates, "Select the single best option.", layout)
    if p == "noul":
        tm = row.get("true_meaning")
        return optio_text("noul", row["question"], ["no", "yes"],
                          "Answer no or yes" + (f" (yes means: {tm})." if tm else "."), layout)
    k = int(row["levels"])
    return optio_text("score", row["question"], score_level_texts(k, row.get("criteria")),
                      f"Rate on an ordinal scale from 0 to {k - 1}.", layout)
