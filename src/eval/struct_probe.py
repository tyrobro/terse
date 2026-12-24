"""Structured-output probe: seeded, template-based text-to-JSON extraction and tool selection.

Everything is generated deterministically from integer seeds, so the probe can be regenerated
exactly. Items are scored on valid-JSON rate, field-level accuracy (extraction) and
tool-selection accuracy (tool calls). A base model is few-shot prompted (default 3 shots) with
examples drawn from a separate seed, and decoded greedily until the first newline.

Usage (run from the repo root, e.g. on Kaggle):
    python -m src.eval.struct_probe --model Qwen/Qwen3-0.6B-Base --device cuda --n 1000 \\
        --out results/raw/probe_struct_qwen3base.json
    python -m src.eval.struct_probe --dry-run        # print one prompt per kind, no model needed
"""
import argparse
import json
import random
import time
from pathlib import Path

TEST_SEED = 1234
SHOT_SEED = 7

FIRST = ["Alice", "Bruno", "Chen", "Dara", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jamal", "Katya",
         "Liam", "Maya", "Nikhil", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara", "Umar", "Vera",
         "Wei", "Ximena", "Yusuf", "Zoe"]
LAST = ["Anders", "Bianchi", "Cho", "Dubois", "Evans", "Fischer", "Garcia", "Haddad", "Ivanov", "Jensen",
        "Kapoor", "Lopez", "Mori", "Novak", "Okafor", "Petrov", "Quist", "Rossi", "Silva", "Tanaka",
        "Usman", "Varga", "Walker", "Xu", "Yilmaz", "Zhang"]
CITIES = ["Lisbon", "Osaka", "Nairobi", "Toronto", "Pune", "Oslo", "Lima", "Hanoi", "Cairo", "Perth",
          "Dublin", "Seoul", "Austin", "Prague", "Accra", "Quito"]
ROLES = ["nurse", "carpenter", "teacher", "pilot", "chef", "architect", "accountant", "electrician",
         "journalist", "pharmacist", "mechanic", "librarian"]
ITEMS = ["notebook", "lamp", "backpack", "kettle", "keyboard", "poster", "blender", "umbrella", "helmet",
         "cushion"]
EVENTS = ["Spring Concert", "Robotics Fair", "Book Sale", "Chess Open", "Film Night", "Science Expo",
          "Charity Run", "Food Festival"]
VENUES = ["Grand Hall", "City Library", "Riverside Park", "Tech Hub", "Old Theatre", "Community Center"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
SUBJECTS = ["the budget review", "tomorrow's meeting", "the project deadline", "your invoice",
            "the team lunch", "the schedule change"]
CURRENCIES = ["USD", "EUR", "JPY", "INR", "GBP", "CAD"]
QUERIES = ["history of the bicycle", "best hiking trails near Oslo", "how vaccines work",
           "cheap flights to Lima", "python list comprehension", "origin of the word robot"]
CAL_TITLES = EVENTS + ["dentist visit", "team standup", "piano lesson"]

TOOLS = {
    "get_weather": ["city"],
    "set_alarm": ["time"],
    "send_email": ["to", "subject"],
    "convert_currency": ["amount", "from_currency", "to_currency"],
    "search_web": ["query"],
    "add_calendar_event": ["title", "date"],
}
TOOL_HEADER = (
    "You can call these tools:\n"
    + "".join(f"- {name}({', '.join(args)})\n" for name, args in TOOLS.items())
    + "Pick the right tool for each request and give the call as JSON.\n\n"
)
EXTRACT_HEADER = "Extract the information from each text as JSON.\n\n"


def a_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def _date(rng):
    return f"{rng.choice(MONTHS)} {rng.randint(1, 28)}"


def _name(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def gen_extract(rng):
    kind = rng.choice(["person", "order", "event"])
    t = rng.randint(0, 2)
    if kind == "person":
        name, age, role, city = _name(rng), rng.randint(19, 71), rng.choice(ROLES), rng.choice(CITIES)
        text = [
            f"{name} is {a_an(role)} {role} based in {city}, aged {age}.",
            f"{name}, {age}, works as {a_an(role)} {role} in {city}.",
            f"Meet {name}: {a_an(role)} {role} from {city}, {age} years old.",
        ][t]
        gold = {"name": name, "age": age, "role": role, "city": city}
    elif kind == "order":
        cust, qty, item = _name(rng), rng.randint(2, 9), rng.choice(ITEMS)
        price, date = rng.randint(8, 480), _date(rng)
        text = [
            f"{cust} ordered {qty} {item}s for ${price} on {date}.",
            f"On {date}, {cust} bought {qty} {item}s and paid ${price}.",
            f"{cust}: {qty} {item}s, ${price} total, placed {date}.",
        ][t]
        gold = {"customer": cust, "item": item, "quantity": qty, "price": price, "date": date}
    else:
        title, venue, city, date = rng.choice(EVENTS), rng.choice(VENUES), rng.choice(CITIES), _date(rng)
        text = [
            f"The {title} takes place at the {venue} in {city} on {date}.",
            f"Join us on {date} in {city} for the {title} at the {venue}.",
            f"{title} ({city}, {venue}) is scheduled for {date}.",
        ][t]
        gold = {"title": title, "venue": venue, "city": city, "date": date}
    return text, gold, kind


def gen_tool(rng):
    tool = rng.choice(list(TOOLS))
    t = rng.randint(0, 2)
    if tool == "get_weather":
        city = rng.choice(CITIES)
        text = [f"What's the weather like in {city} right now?", f"Will it rain in {city} today?",
                f"Give me the forecast for {city}."][t]
        args = {"city": city}
    elif tool == "set_alarm":
        tm = f"{rng.randint(1, 12)}:{rng.choice([0, 15, 30, 45]):02d} {rng.choice(['am', 'pm'])}"
        text = [f"Wake me up at {tm}.", f"Set an alarm for {tm}.", f"I need an alarm at {tm} tomorrow."][t]
        args = {"time": tm}
    elif tool == "send_email":
        to, subj = rng.choice(FIRST), rng.choice(SUBJECTS)
        text = [f"Email {to} about {subj}.", f"Send a message to {to} with the subject {subj}.",
                f"Write to {to} regarding {subj}."][t]
        args = {"to": to, "subject": subj}
    elif tool == "convert_currency":
        amt = rng.randint(5, 900)
        frm, to = rng.sample(CURRENCIES, 2)
        text = [f"How much is {amt} {frm} in {to}?", f"Convert {amt} {frm} to {to}.",
                f"What is {amt} {frm} worth in {to}?"][t]
        args = {"amount": amt, "from_currency": frm, "to_currency": to}
    elif tool == "search_web":
        q = rng.choice(QUERIES)
        text = [f"Look up {q}.", f"Search the web for {q}.", f"Find information about {q}."][t]
        args = {"query": q}
    else:
        title, date = rng.choice(CAL_TITLES), _date(rng)
        text = [f"Add {title} to my calendar on {date}.", f"Schedule {title} for {date}.",
                f"Put {title} on {date} in my calendar."][t]
        args = {"title": title, "date": date}
    return text, {"tool": tool, "arguments": args}


def make_items(seed: int, n: int):
    """n items, alternating extraction and tool-selection, fully determined by the seed."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        if i % 2 == 0:
            text, gold, sub = gen_extract(rng)
            items.append({"id": i, "kind": "extract", "sub": sub, "text": text, "gold": gold})
        else:
            text, gold = gen_tool(rng)
            items.append({"id": i, "kind": "tool", "text": text, "gold": gold})
    return items


def pick_shots(item, pool, k, seed):
    rng = random.Random(f"{seed}-{item['id']}")
    # same kind (and, for extraction, same record type) so that the output schema is shown in the shots
    cands = [s for s in pool if s["kind"] == item["kind"] and s.get("sub") == item.get("sub")
             and s["text"] != item["text"]]
    return rng.sample(cands, k)


def build_prompt(item, shots):
    if item["kind"] == "extract":
        body = "".join(f"Text: {s['text']}\nJSON: {json.dumps(s['gold'])}\n\n" for s in shots)
        return EXTRACT_HEADER + body + f"Text: {item['text']}\nJSON:"
    body = "".join(f"Request: {s['text']}\nCall: {json.dumps(s['gold'])}\n\n" for s in shots)
    return TOOL_HEADER + body + f"Request: {item['text']}\nCall:"


def _parse(output: str):
    line = output.strip().split("\n")[0].strip() if output.strip() else ""
    try:
        obj = json.loads(line)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _norm(v):
    return str(v).strip().lower()


def _field_acc(pred, gold):
    if not isinstance(pred, dict):
        return 0.0
    return sum(1 for k, v in gold.items() if k in pred and _norm(pred[k]) == _norm(v)) / len(gold)


def score_item(item, output: str) -> dict:
    pred = _parse(output)
    row = {"kind": item["kind"], "valid": pred is not None}
    if item["kind"] == "extract":
        row["field_acc"] = _field_acc(pred, item["gold"])
        row["exact"] = float(pred is not None and row["field_acc"] == 1.0 and len(pred) == len(item["gold"]))
    else:
        row["tool_ok"] = float(pred is not None and pred.get("tool") == item["gold"]["tool"])
        args = pred.get("arguments") if pred is not None else None
        row["arg_acc"] = _field_acc(args, item["gold"]["arguments"])
    return row


def aggregate(rows) -> dict:
    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs) if xs else float("nan")

    ex = [r for r in rows if r["kind"] == "extract"]
    tl = [r for r in rows if r["kind"] == "tool"]
    return {
        "n_items": len(rows),
        "valid_json_rate": mean(float(r["valid"]) for r in rows),
        "extract_valid_json_rate": mean(float(r["valid"]) for r in ex),
        "extract_field_acc": mean(r["field_acc"] for r in ex),
        "extract_exact_match": mean(r["exact"] for r in ex),
        "tool_valid_json_rate": mean(float(r["valid"]) for r in tl),
        "tool_selection_acc": mean(r["tool_ok"] for r in tl),
        "tool_arg_acc": mean(r["arg_acc"] for r in tl),
    }


def generate_all(model, tok, prompts, batch, max_new_tokens, device):
    import torch

    outs = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in g[:, enc["input_ids"].shape[1] :]:
            outs.append(tok.decode(row, skip_special_tokens=True))
        if (i // batch) % 10 == 0:
            print(f"  generated {min(i + batch, len(prompts))}/{len(prompts)}")
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    test = make_items(TEST_SEED, args.n)
    pool = make_items(SHOT_SEED, 120)
    prompts = [build_prompt(it, pick_shots(it, pool, args.shots, SHOT_SEED)) for it in test]

    if args.dry_run:
        for kind in ("extract", "tool"):
            i = next(i for i, it in enumerate(test) if it["kind"] == kind)
            print(f"----- {kind} prompt (item {i}) -----\n{prompts[i]}\n----- gold -----\n{json.dumps(test[i]['gold'])}\n")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, args.dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = model.to(args.device).eval()

    t0 = time.time()
    outputs = generate_all(model, tok, prompts, args.batch, args.max_new_tokens, args.device)
    rows = [score_item(it, o) for it, o in zip(test, outputs)]
    res = aggregate(rows)
    res["config"] = {"model": args.model, "dtype": args.dtype, "n": args.n, "shots": args.shots,
                     "test_seed": TEST_SEED, "shot_seed": SHOT_SEED, "seconds": round(time.time() - t0)}
    res["samples"] = [{"kind": it["kind"], "gold": it["gold"], "output": o.strip().split("\n")[0][:300]}
                      for it, o in list(zip(test, outputs))[:24]]
    for k, v in res.items():
        if isinstance(v, float):
            print(f"{k:<26} {100 * v:6.1f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
