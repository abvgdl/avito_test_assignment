"""Export the fixed P2 pilot for manual web-chat inference and score it locally."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import pseudo_labels as pl
from .prompt_metrics import agreement, contrast
from .prompt_pilot import prompt, select

WEB_INSTRUCTIONS = """
Веб-версия задания. В приложенном текстовом файле каждая строка — независимый JSON-объект с полями id, vertical, lines. id — технический номер диалога, не часть переписки.
Применяй инструкцию P2 к каждому объекту независимо. Не используй соседние диалоги как контекст. Не меняй порядок и не пропускай NONE.
Верни только JSONL (один JSON-объект на каждую входную строку) с полями id, line, price, review. Сохрани id буквально. Например:
{"id":"D0000","line":2,"price":"12,5к","review":false}
{"id":"D0001","line":0,"price":"NONE","review":false}
Это только примеры формата. Разметь все строки входного файла. Не создавай фиктивных диалогов. Если доступно создание файлов, сохрани полный результат в файл answers.jsonl и предоставь его для скачивания. Иначе выведи весь JSONL в одном блоке кода без пояснений. Перед завершением проверь количество строк и уникальность id.
"""


def records(ds):
    return [
        dict(id=f"D{i:04d}", **json.loads(pl.messages(d)[1]["content"]))
        for i, d in enumerate(ds, 1)
    ]


def export(data, out):
    ds = select(pl.load_dialogues(data / "val.csv", True), "pilot")
    base = prompt("P2", data)
    if hashlib.sha256(base.encode()).hexdigest() != (
        "9514a4096ac0bc35efba4fe244d329fb841a23a51d9245a9f4095d89f6259c8f"
    ):
        raise ValueError("P2 differs from the original pilot")
    out.mkdir(parents=True, exist_ok=True)
    items = records(ds)
    instr = out / "prompt_P2_web.txt"
    instr.write_text(base + "\n" + WEB_INSTRUCTIONS, encoding="utf-8")

    def write(path, rows):
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )

    write(out / "val_pilot_400.txt", items)
    batches = []
    for i in range(4):
        path = out / f"val_batch_{i + 1:02d}.txt"
        write(path, items[i::4])
        batches.append(path)
    with ZipFile(out / "web_pilot_upload.zip", "w", ZIP_DEFLATED) as z:
        for path in [instr, *batches]:
            z.write(path, path.name)
    print("Exported", len(items), "dialogues into", out)


def read_answers(paths, ds):
    expected = {r["id"]: d for r, d in zip(records(ds), ds)}
    found = {}
    for path in paths:
        for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("```"):
                continue
            row = json.loads(line)
            key = row["id"]
            if key not in expected or key in found:
                raise ValueError(f"{path.name}:{lineno}: unknown or duplicate ID")
            try:
                price, *_ = pl.validate(expected[key], row)
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{key}: invalid price, line or review") from e
            found[key] = price
    missing = sorted(set(expected) - found.keys())
    if missing:
        raise ValueError(f"Missing {len(missing)} IDs: {', '.join(missing)}")
    return [found[key] for key in expected]


def score(args):
    ds = select(pl.load_dialogues(args.data / "val.csv", True), "pilot")
    labels = read_answers(args.answers, ds)
    result = pl.exact_macro_f1(ds, labels)
    result["exact"] = sum(d.target == label for d, label in zip(ds, labels))
    if args.baseline:
        base = pl.aligned(args.baseline, ds, "pseudo_target")
        result["vs_api_p2"] = contrast(ds, base, labels)
    if args.pair:
        result.update(agreement(ds, labels, json.loads(args.pair.read_text())))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "web_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "score"])
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/pseudo/web_pilot"))
    p.add_argument("--answers", type=Path, nargs="+")
    p.add_argument("--baseline", type=Path)
    p.add_argument("--pair", type=Path)
    args = p.parse_args()
    if args.mode == "export":
        export(args.data, args.out)
    elif not args.answers:
        p.error("score requires --answers")
    else:
        score(args)
