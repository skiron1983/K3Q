from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, getcontext
from fractions import Fraction
import re
import unicodedata
from typing import Callable, Optional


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
            self._solve_geometry_and_words,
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
        n = self._NUMBER
        patterns: list[tuple[str, str, Callable[[Decimal, Decimal], Optional[Decimal]], str]] = [
            (rf"(?:was ist|rechne|berechne)?\s*{n}\s*(?:\+|plus|pluss)\s*{n}", "plus", lambda a, b: a + b, "{a} plus {b} ist {r}."),
            (rf"(?:was ist|rechne|berechne)?\s*{n}\s*(?:-|minus|minnus)\s*{n}", "minus", lambda a, b: a - b, "{a} minus {b} ist {r}."),
            (rf"(?:was ist|rechne|berechne)?\s*{n}\s*(?:\*|x|mal|mahl)\s*{n}", "multiply", lambda a, b: a * b, "{a} mal {b} ist {r}."),
            (rf"(?:was ist|rechne|berechne)?\s*{n}\s*(?:/|geteilt durch|durch)\s*{n}", "divide", self._divide, "{a} geteilt durch {b} ist {r}."),
            (rf"addiere\s+{n}\s+und\s+{n}", "plus", lambda a, b: a + b, "{a} plus {b} ist {r}."),
            (rf"subtrahiere\s+{n}\s+von\s+{n}", "minus", lambda a, b: b - a, "{b} minus {a} ist {r}."),
            (rf"multipliziere\s+{n}\s+mit\s+{n}", "multiply", lambda a, b: a * b, "{a} mal {b} ist {r}."),
            (rf"dividiere\s+{n}\s+durch\s+{n}", "divide", self._divide, "{a} geteilt durch {b} ist {r}."),
        ]
        for pattern, kind, op, template in patterns:
            match = self._match(pattern, text)
            if not match:
                continue
            nums = self._numbers(match.group(1), match.group(2))
            if nums is None:
                return None
            result = op(nums[0], nums[1])
            if result is None or abs(result) > self.max_abs_value:
                return None
            answer = template.format(a=self._fmt(nums[0]), b=self._fmt(nums[1]), r=self._fmt(result))
            return MathSkillResult(answer, kind, notes=("guarded-arithmetic",))
        return None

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

    def _solve_geometry_and_words(self, text: str) -> Optional[MathSkillResult]:
        n = self._NUMBER
        match = self._match(rf"lena hat {n} euro und bekommt {n} euro dazu wie viel hat sie jetzt", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2))
            if nums is None:
                return None
            return MathSkillResult(f"Lena hat jetzt {self._fmt(nums[0] + nums[1])} Euro.", "word_addition", notes=("guarded-word",))
        match = self._match(rf"ein lager hat {n} teile es werden {n} teile entnommen wie viele bleiben", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2))
            if nums is None:
                return None
            return MathSkillResult(f"Es bleiben {self._fmt(nums[0] - nums[1])} Teile.", "word_subtraction", notes=("guarded-word",))
        match = self._match(rf"ein rechteck ist {n} cm lang und {n} cm breit wie gross ist die flaeche", text)
        if match:
            nums = self._numbers(match.group(1), match.group(2))
            if nums is None:
                return None
            return MathSkillResult(f"Die Flaeche ist {self._fmt(nums[0])} mal {self._fmt(nums[1])} = {self._fmt(nums[0] * nums[1])} Quadratzentimeter.", "geometry", notes=("guarded-geometry",))
        return None
