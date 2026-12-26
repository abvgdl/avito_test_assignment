"""One prompt per process, with shared SQLite cache and a blind validation sample."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError

from . import pseudo_labels as pl

BASE = pl.PROMPT
BOUNDS = """
Правила точной разметки цены:
Копируй только саму сумму и явно относящиеся к ней обозначения масштаба и валюты. Сохрани регистр, внутренние пробелы, десятичные знаки, сокращения и опечатки. Не добавляй валюту или нули. Не включай предлоги, слова торга, единицы времени, коммунальные платежи, внешние пробелы и конечную пунктуацию, даже точку в конце сокращения. Если покупатель предлагает диапазон, скопируй только верхнюю границу, без тире и нижней границы. Не склеивай части из разных мест. Номер line бери из первого элемента строки BUYER. Перед ответом проверь, что price встречается в ней буквально. Для NONE line всегда 0."""


def select(ds, split):
    pilot = pl.sample(ds, "pilot")
    if split == "pilot":
        return pilot
    used = {d.chat_id for d in pilot}
    return [d for d in ds if d.chat_id not in used]


def run(args):
    if args.send and args.profile in ("P2", "P3") and not args.allow_train_examples:
        raise ValueError(
            "P2/P3 send 24 train examples per request. Require --allow-train-examples."
        )
    ds = select(pl.load_dialogues(args.data / "val.csv", True), args.split)
    if args.split == "pilot":
        pl.aligned(args.baseline, ds, "pseudo_target")
    pl.PROMPT = prompt(args.profile, args.data)
    name = args.profile + "_" + args.split
    fingerprint = hashlib.sha256(pl.PROMPT.encode()).hexdigest()
    print(name, len(ds), fingerprint, flush=True)
    if not args.send:
        return

    approved = {
        "P2": "9514a4096ac0bc35efba4fe244d329fb841a23a51d9245a9f4095d89f6259c8f",
        "P3": "23921c58b7901932dd7d62bf8b872ea9985e0fd35becab668d2549ee51e86376",
    }
    if args.profile in approved and fingerprint != approved[args.profile]:
        raise ValueError("Prompt or demonstrations changed. Review before sending.")

    def worker(i):
        for attempt in range(4):
            try:
                pl.run_labels(
                    ds[i :: args.workers],
                    args.out,
                    args.model,
                    True,
                    f"{name}_part{i}",
                    args.token_limit,
                )
                return True
            except (ValueError, KeyError, TimeoutError, URLError, ConnectionError) as exc:
                if isinstance(exc, HTTPError) and exc.code in (401, 403):
                    raise
                print(i, type(exc).__name__, getattr(exc, "code", ""), flush=True)
                time.sleep(2**attempt)
        return False

    with ThreadPoolExecutor(args.workers) as pool:
        completed = list(pool.map(worker, range(args.workers)))
    if not all(completed):
        raise RuntimeError("Incomplete run. Re-run to resume from cache.")
    pl.run_labels(ds, args.out, args.model, True, name, args.token_limit)
    report = pl.evaluate(ds, args.out / (name + ".csv"), [], args.split)
    report.update(prompt_sha256=fingerprint, model=args.model)
    (args.out / (name + ".json")).write_text(json.dumps(report, indent=2))
    print(report)


DEMO_ROWS = (
    61,
    225,
    393,
    167,
    3034,
    425,
    44,
    142,
    90,
    411,
    67,
    1774,
    314,
    733,
    1279,
    6509,
    15121,
    611,
    711,
    14342,
    7527,
    850,
    13094,
    1834,
)
ROLES = """
До выбора цены классифицируй каждую сумму отдельно, учитывая автора и направление платежа. Роли: предложение BUYER, бюджет BUYER, явное согласие BUYER, цена SELLER, запрос тарифа, отказ BUYER, размер скидки, отдельная доставка, обратная продажа, постороннее число. Оставь только первые три роли. Среди них выбери максимум, учитывая масштаб. Если таких ролей нет, верни NONE. Выполни классификацию внутри задачи, в ответе сохрани только исходный формат JSON."""


def examples(data):
    train = pl.load_dialogues(data / "train.csv", True)
    parts = [
        "Примеры с эталонной разметкой. B — BUYER, S — SELLER. После стрелки дан только price."
    ]
    for i in DEMO_ROWS:
        d = train[i]
        if any(pl.CONTACT.search(m.text) for m in d.messages):
            raise ValueError("Check demonstration contacts")
        text = " | ".join(("S " if m.side else "B ") + m.text for m in d.messages)
        parts.append(f"{d.vertical} {text} → {d.target}")
    block = "\n" + "\n".join(parts) + "\nКонец примеров. Разметь только следующий диалог."

    if (
        hashlib.sha256(block.encode()).hexdigest()
        != "fb077759b406d69ca6adbe0fd960d71ef19fb4353489fa7ce6dcf24da541dafd"
    ):
        raise ValueError("Demonstrations changed. Review before sending.")
    return block


def prompt(profile, data):
    if profile == "P1":
        return BASE + BOUNDS
    if profile in ("P2", "P3"):
        return BASE + BOUNDS + examples(data) + (ROLES if profile == "P3" else "")
    raise ValueError(profile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=["P1", "P2", "P3"])
    p.add_argument("--split", choices=["pilot", "remaining"], default="pilot")
    p.add_argument("--baseline", type=Path, default=Path("runs/pseudo/opus55/pilot.csv"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/pseudo/prompts"))
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--token-limit", type=int, default=6000000)
    p.add_argument("--send", action="store_true")
    p.add_argument("--allow-train-examples", action="store_true")
    run(p.parse_args())
