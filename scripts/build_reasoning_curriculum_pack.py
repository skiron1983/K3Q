from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path


DEFAULT_OUT = Path("D:/ki training/hq_reasoning_core")


def row(prompt: str, completion: str, label: str) -> dict[str, str]:
    return {
        "group": "reasoning",
        "source": "hq_reasoning_curriculum_v1",
        "label": label,
        "prompt": " ".join(prompt.split()),
        "completion": " ".join(completion.split()),
    }


def doubling_cases() -> list[dict[str, str]]:
    subjects = [
        ("Eine Seerose", "den See", "voller Seerosen"),
        ("Eine Alge", "das Becken", "voller Algen"),
        ("Eine Bakterienkultur", "die Schale", "voll"),
        ("Eine Datei", "den Speicher", "voll"),
        ("Eine Pflanze", "die Flaeche", "bedeckt"),
        ("Ein Datensatz", "den Speicherbereich", "voll"),
    ]
    templates = [
        "{subject} verdoppelt sich jeden Tag. Nach {days} Tagen ist {place} {full}. An welchem Tag ist {place} zur Haelfte gefuellt?",
        "{subject} verdoppelt seine Menge taeglich. Am Tag {days} ist {place} {full}. Wann war {place} halb voll?",
        "{subject} waechst so, dass sich die Menge pro Tag verdoppelt. Nach {days} Tagen ist {place} {full}. Nach wie vielen Tagen war die Haelfte erreicht?",
        "{subject} verdoppelt sich jeden Tag; am {days}. Tag ist {place} {full}. Welcher Tag entspricht der halben Menge?",
    ]
    cases: list[dict[str, str]] = []
    for days in range(6, 61):
        for subject, place, full in subjects:
            answer_day = days - 1
            for template in templates:
                prompt = template.format(subject=subject, days=days, place=place, full=full)
                completion = (
                    f"Am Tag {answer_day}. Bei einer Verdopplung ist die Menge einen Schritt vor dem vollen Zustand "
                    f"genau halb so gross. Wenn {place} am Tag {days} {full} ist, war {place} am Tag {answer_day} halb voll."
                )
                cases.append(row(prompt, completion, "doubling_backward"))
    return cases


def arithmetic_expression_cases() -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    prompts = [
        ("Was ist {a} plus {b}?", "{a} plus {b} ist {r}."),
        ("Rechne {a} minus {b}.", "{a} minus {b} ist {r}."),
        ("Wie viel ist {a} mal {b}?", "{a} mal {b} ist {r}."),
        ("Berechne {a} geteilt durch {b}.", "{a} geteilt durch {b} ist {r}."),
    ]
    for a in range(-40, 81):
        for b in range(1, 41):
            operations = [
                (a + b, prompts[0], "addition"),
                (a - b, prompts[1], "subtraction"),
                (a * b, prompts[2], "multiplication"),
            ]
            if a % b == 0:
                operations.append((a // b, prompts[3], "division"))
            for result, (prompt_t, completion_t), label in operations:
                prompt = prompt_t.format(a=a, b=b)
                completion = completion_t.format(a=a, b=b, r=result)
                cases.append(row(prompt, completion, label))
    for a in range(1, 31):
        for b in range(1, 16):
            for c in range(1, 12):
                result = a + b * c
                cases.append(
                    row(
                        f"Berechne {a} plus {b} mal {c}.",
                        f"Punktrechnung geht vor Strichrechnung: {b} mal {c} = {b * c}. Danach {a} plus {b * c} = {result}. Ergebnis: {result}.",
                        "order_of_operations",
                    )
                )
                grouped = (a + b) * c
                cases.append(
                    row(
                        f"Berechne ({a} plus {b}) mal {c}.",
                        f"Zuerst die Klammer: {a} plus {b} = {a + b}. Dann {a + b} mal {c} = {grouped}. Ergebnis: {grouped}.",
                        "parentheses",
                    )
                )
    return cases


def fraction_cases() -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    for a in range(1, 10):
        for b in range(2, 13):
            for c in range(1, 10):
                for d in range(2, 13):
                    if len(cases) >= 900:
                        return cases
                    left_num = a * d
                    right_num = c * b
                    denom = b * d
                    total_num = left_num + right_num
                    if total_num % denom == 0:
                        result = str(total_num // denom)
                    else:
                        result = f"{total_num}/{denom}"
                    prompt = f"Was ist {a}/{b} plus {c}/{d}?"
                    completion = (
                        f"Ich bringe beide Brueche auf den gemeinsamen Nenner {denom}. "
                        f"{a}/{b} wird zu {left_num}/{denom}, {c}/{d} wird zu {right_num}/{denom}. "
                        f"Zusammen ergibt das {result}."
                    )
                    cases.append(row(prompt, completion, "fractions"))
    return cases


def percent_cases() -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    for percent in [5, 10, 12.5, 15, 20, 25, 30, 40, 50, 75]:
        for base in range(20, 501, 10):
            value = base * percent / 100
            cases.append(
                row(
                    f"Wie viel sind {percent:g} Prozent von {base}?",
                    f"{percent:g} Prozent bedeutet {percent:g} von 100. Also {base} mal {percent:g} geteilt durch 100 = {value:g}.",
                    "percent",
                )
            )
    for base in range(20, 301, 10):
        for percent in [5, 10, 15, 20, 25, 30]:
            reduced = base * (100 - percent) / 100
            increased = base * (100 + percent) / 100
            cases.append(row(f"{base} wird um {percent} Prozent reduziert. Was ist das Ergebnis?", f"{percent} Prozent von {base} sind {base * percent / 100:g}. Reduziert ergibt das {reduced:g}.", "percent_change"))
            cases.append(row(f"{base} wird um {percent} Prozent erhoeht. Was ist das Ergebnis?", f"{percent} Prozent von {base} sind {base * percent / 100:g}. Erhoeht ergibt das {increased:g}.", "percent_change"))
    return cases


def equation_cases() -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    for a in range(2, 13):
        for x in range(-20, 41):
            for b in range(-25, 26, 5):
                c = a * x + b
                op = "plus" if b >= 0 else "minus"
                b_abs = abs(b)
                prompt = f"Loese nach x: {a}x {op} {b_abs} = {c}."
                completion = (
                    f"Zuerst den Zusatzterm rueckgaengig machen: {a}x = {a * x}. "
                    f"Dann durch {a} teilen: x = {x}."
                )
                cases.append(row(prompt, completion, "linear_equation"))
    return cases


def work_rate_cases() -> list[dict[str, str]]:
    actors = ["Traktoren", "Pumpen", "Arbeiter", "Maschinen", "Drucker", "Roboter"]
    tasks = ["ein Feld", "einen Keller", "eine Lieferung", "eine Flaeche", "einen Auftrag", "einen Stapel"]
    units = ["Minuten", "Stunden", "Tage"]
    cases: list[dict[str, str]] = []
    for first in range(2, 9):
        for second in range(2, 13):
            if first == second:
                continue
            for time_value in [12, 18, 24, 30, 36, 48, 60]:
                result = first * time_value / second
                if abs(result - round(result, 2)) > 1.0e-9:
                    continue
                actor = actors[(first + second + time_value) % len(actors)]
                task = tasks[(first * 3 + second) % len(tasks)]
                unit = units[(time_value + first) % len(units)]
                prompt = f"{first} {actor} brauchen fuer {task} {time_value} {unit}. Wie lange brauchen {second} {actor}?"
                completion = (
                    f"{first} {actor} schaffen die Arbeit in {time_value} {unit}. "
                    f"Die Arbeitsmenge bleibt gleich, deshalb ist die Zeit umgekehrt proportional zur Anzahl. "
                    f"{first} mal {time_value} geteilt durch {second} = {result:g}. "
                    f"{second} {actor} brauchen {result:g} {unit}."
                )
                cases.append(row(prompt, completion, "inverse_work_rate"))
    return cases


def direct_ratio_cases() -> list[dict[str, str]]:
    nouns = ["Hefte", "Schrauben", "Sensoren", "Kabel", "Kisten", "Tickets"]
    cases: list[dict[str, str]] = []
    for amount in range(2, 13):
        for price in [3, 4, 5, 6, 8, 10, 12]:
            for target in range(3, 25):
                if target == amount:
                    continue
                noun = nouns[(amount + price + target) % len(nouns)]
                unit_price = price / amount
                result = unit_price * target
                if abs(result - round(result, 2)) > 1.0e-9:
                    continue
                prompt = f"{amount} {noun} kosten {price} Euro. Was kosten {target} {noun}?"
                completion = (
                    f"Zuerst der Preis pro Stueck: {price} geteilt durch {amount} = {unit_price:g} Euro. "
                    f"Fuer {target} {noun}: {unit_price:g} mal {target} = {result:g} Euro."
                )
                cases.append(row(prompt, completion, "direct_ratio"))
    return cases


def reasoning_rule_cases() -> list[dict[str, str]]:
    return [
        row(
            "Wie rechnest du eine Mathe-Textaufgabe sicher?",
            "Ich bestimme zuerst, welche Groessen gegeben sind, welche Groesse gesucht ist und welche Beziehung gilt. Dann rechne ich Schritt fuer Schritt und pruefe, ob das Ergebnis zur Frage passt.",
            "reasoning_rule_general",
        ),
        row(
            "Warum reicht es bei Mathe nicht, nur Woerter im Satz zu erkennen?",
            "Weil dieselben Woerter unterschiedliche Beziehungen beschreiben koennen. Entscheidend ist die Struktur: Addition, Subtraktion, Multiplikation, Division, direkte Proportion, umgekehrte Proportion oder Rueckwaertsdenken.",
            "reasoning_rule_structure",
        ),
        row(
            "Warum ist bei einer taeglichen Verdopplung der halbe Zustand einen Tag vor dem vollen Zustand?",
            "Weil der letzte Schritt wieder eine Verdopplung ist. Direkt vor dem vollen Zustand muss die Menge deshalb genau halb so gross gewesen sein.",
            "reasoning_rule_doubling",
        ),
        row(
            "Wie erkenne ich bei einer Textaufgabe, ob ich vorwaerts oder rueckwaerts denken muss?",
            "Wenn nach einem frueheren Zustand gefragt wird, arbeite ich vom bekannten Endzustand rueckwaerts. Bei Verdopplung bedeutet ein Schritt rueckwaerts Halbierung.",
            "reasoning_rule_backward",
        ),
        row(
            "Wie loest man Aufgaben, bei denen mehr Maschinen dieselbe Arbeit erledigen?",
            "Bei gleicher Arbeit ist die Zeit umgekehrt proportional zur Anzahl der Maschinen. Mehr Maschinen bedeuten weniger Zeit: alte Anzahl mal alte Zeit geteilt durch neue Anzahl.",
            "reasoning_rule_inverse_rate",
        ),
    ]


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows)
    path.write_text(content, encoding="utf-8")


def build_pack(out_dir: Path, *, train_limit: int, val_limit: int, seed: int) -> dict[str, object]:
    all_rows = (
        arithmetic_expression_cases()
        + fraction_cases()
        + percent_cases()
        + equation_cases()
        + doubling_cases()
        + work_rate_cases()
        + direct_ratio_cases()
        + reasoning_rule_cases()
    )
    random.Random(seed).shuffle(all_rows)
    train = all_rows[: max(1, train_limit)]
    val = all_rows[max(1, train_limit) : max(1, train_limit) + max(1, val_limit)]
    if len(val) < max(1, val_limit):
        val = all_rows[-max(1, val_limit) :]
    train_path = out_dir / "reasoning_core_train.jsonl"
    val_path = out_dir / "reasoning_core_val.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    audit = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_path": str(train_path),
        "validation_path": str(val_path),
        "train_rows": len(train),
        "validation_rows": len(val),
        "available_rows": len(all_rows),
        "seed": seed,
        "labels": sorted({item["label"] for item in all_rows}),
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build high-quality German reasoning curriculum samples.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--train-limit", type=int, default=6000)
    parser.add_argument("--val-limit", type=int, default=800)
    parser.add_argument("--seed", type=int, default=174)
    args = parser.parse_args()
    audit = build_pack(Path(args.out_dir), train_limit=args.train_limit, val_limit=args.val_limit, seed=args.seed)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
