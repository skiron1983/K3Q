from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, getcontext
from fractions import Fraction
import re
import unicodedata
from typing import Optional


getcontext().prec = 28


@dataclass(frozen=True)
class MathSkillResult:
    answer: str
    kind: str
    confidence: float = 0.99
    notes: tuple[str, ...] = ()


class MathSkill:
    """Small guarded arithmetic witness.

    The skill is intentionally narrow. It never evaluates arbitrary user text
    and returns no result unless the full prompt matches one of the supported
    arithmetic forms.
    """

    _NUMBER = r"([-+]?\d+(?:[.,]\d+)?)"
    _QUESTION_PREFIX = r"(?:was ist|wie viel ist|wieviel ist|wie viel sind|wieviel sind|wie viel|wieviel|rechne|berechne)"

    def __init__(self, *, enabled: bool = False, max_abs_value: float = 1_000_000_000.0) -> None:
        self.enabled = bool(enabled)
        self.max_abs_value = Decimal(str(max_abs_value))

    def solve(self, prompt: str) -> Optional[MathSkillResult]:
        if not self.enabled:
            return None
        text = self._fold(prompt)
        if not text:
            return None
        for solver in (
            self._solve_binary_arithmetic,
            self._solve_comparison,
            self._solve_percent,
            self._solve_order_of_operations,
            self._solve_fraction,
            self._solve_linear_equation,
            self._solve_ratio,
            self._solve_work_rate,
        ):
            result = solver(text)
            if result is not None:
                return result
        return None

    def _fold(self, value: str) -> str:
        text = (value or "").casefold()
        text = (
            text.replace("\u00e4", "ae")
            .replace("\u00f6", "oe")
            .replace("\u00fc", "ue")
            .replace("\u00df", "ss")
        )
        text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
        text = text.replace("%", " prozent ")
        text = re.sub(r"[?!.]+", " ", text)
        return " ".join(text.split())

    def _num(self, raw: str) -> Optional[Decimal]:
        try:
            value = Decimal(str(raw).replace(",", "."))
        except (InvalidOperation, ValueError):
            return None
        if abs(value) > self.max_abs_value:
            return None
        return value

    def _numbers(self, *raw_values: str) -> Optional[list[Decimal]]:
        values: list[Decimal] = []
        for raw in raw_values:
            value = self._num(raw)
            if value is None:
                return None
            values.append(value)
        return values

    def _fmt(self, value: Decimal | Fraction) -> str:
        if isinstance(value, Fraction):
            if value.denominator == 1:
                return str(value.numerator)
            return f"{value.numerator}/{value.denominator}"
        if value == value.to_integral_value():
            return str(int(value))
        text = format(value.normalize(), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text.replace(".", ",")

    def _match(self, pattern: str, text: str) -> Optional[re.Match[str]]:
        return re.fullmatch(pattern, text, flags=re.IGNORECASE)

    def _solve_binary_arithmetic(self, text: str) -> Optional[MathSkillResult]:
        expression = self._extract_arithmetic_expression(text)
        if expression is None:
            return None
        tokens = self._tokenize_arithmetic_expression(expression)
        if tokens is None:
            return None
        result = self._evaluate_arithmetic_tokens(tokens)
        if result is None or abs(result) > self.max_abs_value:
            return None
        operators = [token for token in tokens if token in {"+", "-", "*", "/"}]
        if not operators:
            return None
        kind_by_operator = {"+": "plus", "-": "minus", "*": "multiply", "/": "divide"}
        kind = kind_by_operator.get(operators[0], "arithmetic") if len(set(operators)) == 1 else "arithmetic_expression"
        readable = self._format_arithmetic_expression(tokens)
        return MathSkillResult(f"{readable} ist {self._fmt(result)}.", kind, notes=("guarded-expression-parser",))

    def _extract_arithmetic_expression(self, text: str) -> Optional[str]:
        value = f" {text or ''} "
        replacements = [
            (r"\bgeteilt\s+durch\b", " / "),
            (r"\bdividiert\s+durch\b", " / "),
            (r"\bplus\b|\bpluss\b", " + "),
            (r"\bminus\b|\bminnus\b", " - "),
            (r"\bmal\b|\bmahl\b|\bmultipliziert\s+mit\b", " * "),
            (r"\bdurch\b", " / "),
        ]
        for pattern, replacement in replacements:
            value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
        value = re.sub(rf"^\s*(?:{self._QUESTION_PREFIX})\s+", "", value.strip(), flags=re.IGNORECASE)
        value = re.sub(r"\s+(?:aus|gleich|ergibt|ergebnis)\s*$", "", value.strip(), flags=re.IGNORECASE)
        value = " ".join(value.split())
        if not re.search(r"\d", value) or not re.search(r"[+\-*/]", value):
            return None
        return value

    def _tokenize_arithmetic_expression(self, expression: str) -> Optional[list[str]]:
        tokens: list[str] = []
        index = 0
        previous_is_operator = True
        while index < len(expression):
            char = expression[index]
            if char.isspace():
                index += 1
                continue
            if char in "*/()+-":
                if (
                    char in "+-"
                    and previous_is_operator
                    and index + 1 < len(expression)
                    and (expression[index + 1].isdigit() or expression[index + 1] in ".,")
                ):
                    end = index + 1
                    while end < len(expression) and (expression[end].isdigit() or expression[end] in ".,"):
                        end += 1
                    number = self._num(expression[index:end])
                    if number is None:
                        return None
                    tokens.append(self._fmt(number))
                    index = end
                    previous_is_operator = False
                    continue
                tokens.append(char)
                previous_is_operator = char != ")"
                index += 1
                continue
            if char.isdigit() or char in ".,":
                end = index + 1
                while end < len(expression) and (expression[end].isdigit() or expression[end] in ".,"):
                    end += 1
                number = self._num(expression[index:end])
                if number is None:
                    return None
                tokens.append(self._fmt(number))
                index = end
                previous_is_operator = False
                continue
            if char == "x" and not previous_is_operator:
                tokens.append("*")
                previous_is_operator = True
                index += 1
                continue
            return None
        if not self._tokens_are_safe_expression(tokens):
            return None
        return tokens

    def _tokens_are_safe_expression(self, tokens: list[str]) -> bool:
        if len(tokens) < 3:
            return False
        operators = {"+", "-", "*", "/"}
        number_count = 0
        operator_count = 0
        balance = 0
        previous = ""
        for token in tokens:
            if token == "(":
                balance += 1
            elif token == ")":
                balance -= 1
                if balance < 0:
                    return False
            elif token in operators:
                operator_count += 1
                if previous in {"", "(", "+", "-", "*", "/"}:
                    return False
            else:
                if self._num(token) is None:
                    return False
                number_count += 1
                if previous not in {"", "(", "+", "-", "*", "/"}:
                    return False
            previous = token
        return balance == 0 and number_count >= 2 and operator_count >= 1 and previous not in operators | {"("}

    def _evaluate_arithmetic_tokens(self, tokens: list[str]) -> Optional[Decimal]:
        precedence = {"+": 1, "-": 1, "*": 2, "/": 2}
        output: list[str] = []
        operators: list[str] = []
        for token in tokens:
            if self._num(token) is not None:
                output.append(token)
            elif token in precedence:
                while operators and operators[-1] in precedence and precedence[operators[-1]] >= precedence[token]:
                    output.append(operators.pop())
                operators.append(token)
            elif token == "(":
                operators.append(token)
            elif token == ")":
                while operators and operators[-1] != "(":
                    output.append(operators.pop())
                if not operators or operators.pop() != "(":
                    return None
            else:
                return None
        while operators:
            op = operators.pop()
            if op in {"(", ")"}:
                return None
            output.append(op)
        stack: list[Decimal] = []
        for token in output:
            number = self._num(token)
            if number is not None:
                stack.append(number)
                continue
            if len(stack) < 2:
                return None
            right = stack.pop()
            left = stack.pop()
            if token == "+":
                stack.append(left + right)
            elif token == "-":
                stack.append(left - right)
            elif token == "*":
                stack.append(left * right)
            elif token == "/":
                divided = self._divide(left, right)
                if divided is None:
                    return None
                stack.append(divided)
            else:
                return None
        return stack[0] if len(stack) == 1 else None

    def _format_arithmetic_expression(self, tokens: list[str]) -> str:
        names = {"+": "plus", "-": "minus", "*": "mal", "/": "geteilt durch"}
        parts = [names.get(token, token) for token in tokens]
        text = " ".join(parts)
        text = text.replace("( ", "(").replace(" )", ")")
        return text

    def _divide(self, left: Decimal, right: Decimal) -> Optional[Decimal]:
        if right == 0:
            return None
        return left / right

    def _solve_comparison(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        specs = [
            (rf"(?:welche zahl ist|was ist)?\s*groe?sser\s*:?\s*{n}\s+oder\s+{n}", "greater"),
            (rf"(?:was ist)?\s*kleiner\s*:?\s*{n}\s+oder\s+{n}", "less"),
            (rf"vergleiche\s+{n}\s+und\s+{n}", "compare"),
            (rf"ist\s+{n}\s+groe?sser\s+als\s+{n}", "bool_greater"),
            (rf"ist\s+{n}\s+kleiner\s+als\s+{n}", "bool_less"),
        ]
        for pattern, kind in specs:
            match = self._match(pattern, text)
            if not match:
                continue
            nums = self._numbers(match.group(1), match.group(2))
            if nums is None:
                return None
            a, b = nums
            if kind == "greater":
                answer = f"{self._fmt(max(a, b))} ist groesser." if a != b else f"{self._fmt(a)} und {self._fmt(b)} sind gleich gross."
            elif kind == "less":
                answer = f"{self._fmt(min(a, b))} ist kleiner." if a != b else f"{self._fmt(a)} und {self._fmt(b)} sind gleich gross."
            elif kind == "compare":
                answer = f"{self._fmt(max(a, b))} ist groesser, {self._fmt(min(a, b))} ist kleiner." if a != b else f"{self._fmt(a)} und {self._fmt(b)} sind gleich gross."
            elif kind == "bool_greater":
                answer = ("Ja." if a > b else "Nein.") + f" {self._fmt(a)} ist {'groesser' if a > b else 'nicht groesser'} als {self._fmt(b)}."
            else:
                answer = ("Ja." if a < b else "Nein.") + f" {self._fmt(a)} ist {'kleiner' if a < b else 'nicht kleiner'} als {self._fmt(b)}."
            return MathSkillResult(answer, "comparison", notes=("guarded-comparison",))
        return None

    def _solve_percent(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        percent_of = self._match(rf"(?:wie viel sind|berechne)?\s*{n}\s+prozent\s+von\s+{n}", text)
        if percent_of:
            nums = self._numbers(percent_of.group(1), percent_of.group(2))
            if nums is None:
                return None
            p, base = nums
            value = base * p / Decimal(100)
            return MathSkillResult(f"{self._fmt(p)} Prozent von {self._fmt(base)} sind {self._fmt(value)}.", "percent", notes=("guarded-percent",))
        discount = self._match(rf"ein preis von\s+{n}\s+euro wird um\s+{n}\s+prozent reduziert wie hoch ist der neue preis", text)
        if discount:
            nums = self._numbers(discount.group(1), discount.group(2))
            if nums is None:
                return None
            base, p = nums
            value = base * p / Decimal(100)
            return MathSkillResult(f"{self._fmt(p)} Prozent von {self._fmt(base)} sind {self._fmt(value)}. Der neue Preis ist {self._fmt(base - value)} Euro.", "percent_discount", notes=("guarded-percent",))
        changed = self._match(rf"{n}\s+wird um\s+{n}\s+prozent\s+(erhoeht|verringert) was ist das ergebnis", text)
        if changed:
            nums = self._numbers(changed.group(1), changed.group(2))
            if nums is None:
                return None
            base, p = nums
            value = base * p / Decimal(100)
            result = base + value if changed.group(3) == "erhoeht" else base - value
            return MathSkillResult(f"{self._fmt(p)} Prozent von {self._fmt(base)} sind {self._fmt(value)}. Das Ergebnis ist {self._fmt(result)}.", "percent_change", notes=("guarded-percent",))
        return None

    def _solve_order_of_operations(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        match = self._match(rf"berechne \(\s*{n}\s+plus\s+{n}\s*\) mal {n}", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2), match.group(3))
            if nums is None:
                return None
            a, b, c = nums
            s = a + b
            r = s * c
            return MathSkillResult(f"Zuerst {self._fmt(a)} plus {self._fmt(b)} = {self._fmt(s)}. Dann {self._fmt(s)} mal {self._fmt(c)} = {self._fmt(r)}. Ergebnis: {self._fmt(r)}.", "parentheses", notes=("guarded-order",))
        match = self._match(rf"berechne {n} plus {n} mal {n}", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2), match.group(3))
            if nums is None:
                return None
            a, b, c = nums
            m = b * c
            r = a + m
            return MathSkillResult(f"Punktrechnung zuerst: {self._fmt(b)} mal {self._fmt(c)} = {self._fmt(m)}. Dann {self._fmt(a)} plus {self._fmt(m)} = {self._fmt(r)}. Ergebnis: {self._fmt(r)}.", "order_of_operations", notes=("guarded-order",))
        match = self._match(rf"berechne {n} minus {n} plus {n}", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2), match.group(3))
            if nums is None:
                return None
            a, b, c = nums
            first = a - b
            r = first + c
            return MathSkillResult(f"Von links nach rechts: {self._fmt(a)} minus {self._fmt(b)} = {self._fmt(first)}. Dann plus {self._fmt(c)} = {self._fmt(r)}. Ergebnis: {self._fmt(r)}.", "two_step", notes=("guarded-order",))
        return None

    def _solve_fraction(self, text: str) -> Optional[MathSkillResult]:
        match = self._match(r"was ist (\d+)/(\d+) (plus|minus|mal|geteilt durch) (\d+)/(\d+)", text)
        if not match:
            return None
        a, b, op, c, d = match.groups()
        b_int = int(b)
        d_int = int(d)
        if b_int == 0 or d_int == 0:
            return None
        left = Fraction(int(a), b_int)
        right = Fraction(int(c), d_int)
        if op == "plus":
            result = left + right
        elif op == "minus":
            result = left - right
        elif op == "mal":
            result = left * right
        else:
            if right == 0:
                return None
            result = left / right
        return MathSkillResult(f"{a}/{b} {op} {c}/{d} ist {self._fmt(result)}.", "fractions", notes=("guarded-fraction",))

    def _solve_linear_equation(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        match = self._match(rf"loese nach x:\s*{n}x\s+(plus|minus)\s+{n}\s*=\s*{n}", text)
        if not match:
            return None
        nums = self._numbers(match.group(1), match.group(3), match.group(4))
        if nums is None:
            return None
        a, b, c = nums
        if a == 0:
            return None
        rhs = c - b if match.group(2) == "plus" else c + b
        x = rhs / a
        return MathSkillResult(f"{self._fmt(a)}x {match.group(2)} {self._fmt(b)} = {self._fmt(c)}. Also {self._fmt(a)}x = {self._fmt(rhs)}. Daher x = {self._fmt(x)}.", "linear_equation", notes=("guarded-equation",))

    def _solve_ratio(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        match = self._match(rf"ein verhaeltnis ist {n}\s*:\s*{n} wenn der erste wert {n} ist,?\s*wie gross ist der zweite wert", text)
        if not match:
            return None
        nums = self._numbers(match.group(1), match.group(2), match.group(3))
        if nums is None:
            return None
        first_ratio, second_ratio, first_value = nums
        if first_ratio == 0:
            return None
        factor = first_value / first_ratio
        second_value = second_ratio * factor
        if abs(factor) > self.max_abs_value or abs(second_value) > self.max_abs_value:
            return None
        return MathSkillResult(
            f"Der Faktor ist {self._fmt(factor)}. Der zweite Wert ist {self._fmt(second_ratio)} mal {self._fmt(factor)} = {self._fmt(second_value)}.",
            "ratio",
            notes=("guarded-ratio",),
        )

    def _solve_work_rate(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        need = r"(?:brauchen|braucht|br\w{0,3}uch\w*|benoetigen|benoetigt)"
        how_long = r"(?:wie\s*(?:lange|lang|land)|wielange|wielang|wieland)"
        unit = r"(minuten?|stunden?|tage?)"
        actor = r"([^\W\d_]{3,32})\w*"
        patterns = [
            rf"{n}\s+{actor}\s+{need}\s+(?:fuer\s+)?(.+?)\s+{n}\s+{unit}\s+{how_long}\s+{need}\s+{n}\s+{actor}",
            rf"{n}\s+{actor}\s+{need}\s+{n}\s+{unit}\s+(?:fuer\s+)?(.+?)\s+{how_long}\s+{need}\s+{n}\s+{actor}",
        ]
        for index, pattern in enumerate(patterns):
            match = self._match(pattern, text)
            if not match:
                continue
            if index == 0:
                first_raw, actor_one, _task, time_raw, unit_raw, second_raw, actor_two = match.groups()
            else:
                first_raw, actor_one, time_raw, unit_raw, _task, second_raw, actor_two = match.groups()
            nums = self._numbers(first_raw, time_raw, second_raw)
            if nums is None:
                return None
            first_count, first_time, second_count = nums
            if first_count <= 0 or first_time < 0 or second_count <= 0:
                return None
            result = first_count * first_time / second_count
            if abs(result) > self.max_abs_value:
                return None
            return MathSkillResult(
                (
                    f"{self._fmt(first_count)} {actor_one} brauchen {self._fmt(first_time)} {unit_raw}. "
                    f"Bei {self._fmt(second_count)} {actor_two} sind es {self._fmt(result)} {unit_raw}."
                ),
                "work_rate",
                notes=("guarded-work-rate", "inverse-proportion"),
            )
        return None
