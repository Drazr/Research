"""P5 fixed-ID prompts, strict parsers and tokenizer-boundary checks."""

import json

from src.stage2.schema import check

BINARY_TOKENS = 8
JOINT_TOKENS = 256
PREFIXES = ("", " ")
BINARY = 'Is the category "{category}" present in the image? Reply with exactly Yes or No.'
JOINT = "Which category IDs are present in the image? Reply with a JSON array of category IDs only, in the listed order. Use [] if none are present."
CUE = "Auxiliary cue: {category} = {value}.\n"
LEGEND = "Allowed categories (ID = name):\n"


def prompt(categories, caption, category=None, cue=None):
    check((category is None and cue is None) or category in categories, "Unknown category or joint cue")
    check(cue is None or type(cue) is bool, "Cue must be Boolean")
    legend = LEGEND + "\n".join(f"{key} = {key.rsplit('.', 2)[0].replace('_', ' ')}" for key in categories)
    context = "" if caption is None else f"\n\nCaption:\n{caption}"
    question = JOINT if category is None else BINARY.format(category=category)
    cue_line = "" if cue is None else CUE.format(category=category, value="present" if cue else "absent")
    return f"Identify categories present in the supplied image.\n\n{legend}{context}\n\n{cue_line}{question}"


def parse_binary(output):
    return {"Yes": True, "No": False}.get(output.strip())


def parse_joint(output, categories):
    try:
        ids = json.loads(output)
    except (ValueError, TypeError):
        return None
    if not isinstance(ids, list) or any(not isinstance(i, str) or i not in categories for i in ids):
        return None
    order = [categories.index(i) for i in ids]
    return ids if order == sorted(set(order)) else None


def continuation_ids(tokenizer, rendered):
    """Return the first shared spacing style with two exact, distinct one-token continuations."""
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    for space in PREFIXES:
        ids = {}
        for label in ("Yes", "No"):
            combined = tokenizer.encode(rendered + space + label, add_special_tokens=False)
            if combined[:-1] == prefix and len(combined) == len(prefix) + 1:
                ids[label] = combined[-1]
        if len(ids) == 2 and ids["Yes"] != ids["No"] and not set(ids.values()) & set(tokenizer.all_special_ids):
            return {"prefix": space, "ids": ids}
    return None


def fixtures(categories):
    category = categories[0]
    check(parse_binary("Yes\n") is True and parse_binary("No") is False
          and parse_binary("Yes because") is None, "Binary parser fixture failed")
    check(parse_joint("[]", categories) == [] and parse_joint(json.dumps(categories[:2]), categories) == categories[:2]
          and all(parse_joint(v, categories) is None for v in
                  ("", '["unknown"]', json.dumps([category, category]), json.dumps(categories[:2][::-1]))),
          "Joint parser fixture failed")
    base = prompt(categories, "original", category)
    for cue in (True, False):
        line = CUE.format(category=category, value="present" if cue else "absent")
        check(prompt(categories, "original", category, cue).replace(line, "", 1) == base,
              "Cue prompts do not share the exact neutral template")
    check("Caption:" not in prompt(categories, None), "Image-only template includes a caption")
