from datetime import date

import pytest

from tk_rag import calculators as calc


def test_salary_delay_counts_days_after_due_date_through_payment_day():
    result = calc.salary_delay_compensation(50_000, 21, date(2026, 3, 10), date(2026, 3, 25))
    assert result.details["days"] == 15
    assert result.result == 1050.0  # 50 000 × 21% / 150 × 15
    assert result.article == "236"


def test_salary_delay_rejects_payment_before_due_date():
    with pytest.raises(ValueError):
        calc.salary_delay_compensation(1000, 21, date(2026, 3, 10), date(2026, 3, 10))


def test_vacation_pay_full_year():
    result = calc.vacation_pay(600_000, 28)
    assert result.details["average_daily_earnings"] == 1706.48
    assert result.result == 47781.57  # 600 000 / 12 / 29,3 × 28, rounded once at the end


def test_vacation_pay_with_incomplete_month():
    # 11 full months plus a 30-day month with 15 days worked: 29,3 × 11 + 29,3 / 30 × 15 = 336,95
    result = calc.vacation_pay(550_000, 14, full_months=11, partial_months=[(30, 15)])
    assert result.details["divisor_days"] == 336.95
    assert result.result == 22852.06


def test_vacation_pay_rejects_more_than_twelve_months():
    with pytest.raises(ValueError):
        calc.vacation_pay(100_000, 14, full_months=12, partial_months=[(30, 10)])


def test_overtime_first_two_hours_one_and_a_half_then_double():
    result = calc.overtime_pay(500, [3, 1])
    assert [d["pay"] for d in result.details["per_day"]] == [2500.0, 750.0]
    assert result.result == 3250.0


def test_overtime_from_the_121st_hour_of_the_year_every_hour_is_double():
    # 119 h before: day 1 is hours 120 (×1.5) and 121 (×2); day 2 is past 120, so all ×2.
    result = calc.overtime_pay(500, [2, 3], overtime_hours_before=119)
    assert [d["pay"] for d in result.details["per_day"]] == [1750.0, 3000.0]
    assert result.details["overtime_hours_this_year"] == 124.0
    assert result.result == 4750.0


def test_overtime_rejects_negative_hours_before():
    with pytest.raises(ValueError):
        calc.overtime_pay(500, [1], overtime_hours_before=-1)


def test_vacation_pay_names_the_regulation_only_for_incomplete_months():
    assert "922" not in calc.vacation_pay(600_000, 28).details["note"]
    assert "922" in calc.vacation_pay(550_000, 14, 11, [(30, 15)]).details["note"]


def test_overtime_rejects_empty_hours():
    with pytest.raises(ValueError):
        calc.overtime_pay(500, [])


def test_formula_shows_numbers_the_russian_way():
    result = calc.salary_delay_compensation(50000, 16, date(2026, 10, 15), date(2026, 11, 15))
    assert result.formula == "50\u00a0000 × 16% × 1/150 × 31 дн."
    assert calc.vacation_pay(600000, 14, 12, []).formula == "600\u00a0000 / 351,6 × 14 дн."
