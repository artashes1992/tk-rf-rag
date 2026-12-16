"""Calculators for the three formulas the Labor Code spells out in numbers.

Each one follows the text of its article in the edition the corpus holds
(ст. 236, 139, 152). The one rule taken from outside the Code is the divisor
for incomplete months of vacation pay: article 139 leaves it to the Government,
and it is in p. 10 of the Regulation on average earnings (Government Decree
No. 922 of 24.12.2007).

Money is computed with Decimal and rounded to kopecks at the end. Each result
names the article it comes from, so an answer can cite it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

AVERAGE_MONTH_DAYS = Decimal("29.3")  # ст. 139: среднемесячное число календарных дней
KOPECK = Decimal("0.01")
ANNUAL_OVERTIME_HOURS = Decimal(120)  # ст. 152: в пределах 120 часов в год; со 121-го часа каждый час ×2


@dataclass(frozen=True)
class CalcResult:
    article: str
    result: float
    formula: str
    details: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _money(value: Decimal) -> float:
    return float(value.quantize(KOPECK, rounding=ROUND_HALF_UP))


def _dec(value: float | int | str) -> Decimal:
    return Decimal(str(value))


def _num(value: float | Decimal) -> str:
    """A number the Russian way for the formula line: 50 000, 16, 351,6 (no-break space)."""
    return f"{Decimal(str(value)).normalize():,f}".replace(",", "\u00a0").replace(".", ",")


def salary_delay_compensation(
    amount: float, key_rate_percent: float, due_date: date, paid_date: date
) -> CalcResult:
    """ст. 236: не ниже 1/150 ключевой ставки ЦБ от невыплаченной суммы за каждый день задержки.

    Days run from the day after the due date through the payment day inclusive,
    which is exactly ``paid_date - due_date``.
    """
    if amount <= 0:
        raise ValueError("Сумма задолженности должна быть больше нуля")
    if key_rate_percent <= 0:
        raise ValueError("Ключевая ставка должна быть больше нуля")
    days = (paid_date - due_date).days
    if days <= 0:
        raise ValueError("День выплаты должен быть позже установленного срока")
    value = _dec(amount) * _dec(key_rate_percent) / 100 / 150 * days
    return CalcResult(
        article="236",
        result=_money(value),
        formula=f"{_num(amount)} × {_num(key_rate_percent)}% × 1/150 × {days} дн.",
        details={
            "days": days,
            "note": "Это минимальный размер. Если ключевая ставка менялась, "
            "сумму считают по каждому периоду со своей ставкой и складывают.",
        },
    )


def vacation_pay(
    earnings_12m: float,
    vacation_days: int,
    full_months: int = 12,
    partial_months: list[tuple[int, int]] | None = None,
) -> CalcResult:
    """Отпускные в календарных днях: средний дневной заработок × дни отпуска.

    All 12 months worked in full: earnings / 12 / 29.3 (ст. 139).
    Otherwise: earnings / (29.3 × full months + sum of 29.3 / days in month × days worked)
    over the incomplete months (p. 10 of Government Decree No. 922, see the module
    docstring). ``partial_months`` holds pairs (calendar days in the month,
    calendar days worked in it).
    """
    partial_months = partial_months or []
    if earnings_12m <= 0 or vacation_days <= 0:
        raise ValueError("Заработок и число дней отпуска должны быть больше нуля")
    if not 0 <= full_months <= 12 or full_months + len(partial_months) > 12:
        raise ValueError("Полных и неполных месяцев вместе не может быть больше 12")
    divisor = AVERAGE_MONTH_DAYS * full_months
    for month_days, worked in partial_months:
        if not 0 < worked <= month_days <= 31:
            raise ValueError("В неполном месяце отработано от 1 дня до числа дней в месяце (не больше 31)")
        divisor += AVERAGE_MONTH_DAYS / month_days * worked
    if divisor == 0:
        raise ValueError("В расчетном периоде нет отработанного времени")
    daily = _dec(earnings_12m) / divisor
    pay = daily * vacation_days
    shown_divisor = _num(divisor.quantize(Decimal("0.001")))
    return CalcResult(
        article="139",
        result=_money(pay),
        formula=f"{_num(earnings_12m)} / {shown_divisor} × {_num(vacation_days)} дн.",
        details={
            "average_daily_earnings": _money(daily),
            "divisor_days": float(divisor.quantize(Decimal("0.001"))),
            "note": "Заработок за 12 месяцев берут без отпускных, больничных и других "
            "периодов, когда за работником сохранялся средний заработок."
            + (
                " Неполные месяцы посчитаны по п. 10 Положения об особенностях порядка "
                "исчисления средней заработной платы (Постановление Правительства РФ "
                "от 24.12.2007 № 922): 29,3 / дней в месяце × отработанные дни."
                if partial_months
                else ""
            ),
        },
    )


def overtime_pay(
    hourly_rate: float, overtime_hours_by_day: list[float], overtime_hours_before: float = 0
) -> CalcResult:
    """ст. 152: в пределах 120 часов в год первые два часа в день не менее чем ×1,5,
    последующие не менее чем ×2; начиная со 121-го часа в году каждый час не менее чем ×2.

    ``overtime_hours_before`` is the overtime already worked this calendar year before
    these days: it decides where the 121st hour falls. Days are taken in order.
    """
    if hourly_rate <= 0:
        raise ValueError("Часовая ставка должна быть больше нуля")
    if not overtime_hours_by_day or any(h <= 0 for h in overtime_hours_by_day):
        raise ValueError("Укажите сверхурочные часы по дням, каждое число больше нуля")
    if overtime_hours_before < 0:
        raise ValueError("Сверхурочных часов до этих дней не может быть меньше нуля")
    rate = _dec(hourly_rate)
    year_hours = _dec(overtime_hours_before)
    total = Decimal(0)
    per_day = []
    for hours in overtime_hours_by_day:
        h = _dec(hours)
        # Of the day's first two hours, only the part still within the year's 120 gets ×1.5.
        one_and_half = max(Decimal(0), min(h, Decimal(2), ANNUAL_OVERTIME_HOURS - year_hours))
        pay = rate * (one_and_half * Decimal("1.5") + (h - one_and_half) * 2)
        total += pay
        year_hours += h
        per_day.append({"hours": float(h), "pay": _money(pay)})
    return CalcResult(
        article="152",
        result=_money(total),
        formula="по каждому дню: первые 2 часа × 1,5 × ставка, остальные × 2 × ставка; "
        "со 121-го часа в году каждый час × 2 × ставка",
        details={
            "per_day": per_day,
            "overtime_hours_this_year": float(year_hours),
            "note": "Это минимум по кодексу. Часовую ставку берут с компенсационными и "
            "стимулирующими выплатами. Повышенные размеры могут быть в договоре или "
            "локальных актах; вместо оплаты работник может выбрать дополнительное время отдыха.",
        },
    )
