"""Unit-тести для tools (Завдання 1). Запуск: python -m pytest -q test_tools.py"""

import math

import pytest
from pydantic import ValidationError

from tools import (
    CityNotFoundError,
    CurrencyInput,
    WeatherInput,
    convert_currency,
    get_city_info,
    get_weather,
)


# ── get_weather: коректні входи ──────────────────────────────────
def test_weather_valid_call():
    out = get_weather.invoke({'city': 'Kyiv', 'days': 3})
    assert out.startswith('Kyiv: 15°C')
    assert 'прогноз на 3 дн.' in out


def test_weather_strips_whitespace():
    assert WeatherInput(city='  Lviv  ').city == 'Lviv'


def test_weather_multiword_city_allowed():
    assert WeatherInput(city='Ivano-Frankivsk').city == 'Ivano-Frankivsk'
    assert WeatherInput(city='New York').city == 'New York'


# ── get_weather: помилки валідації Pydantic ──────────────────────
def test_weather_city_too_short_rejected():
    with pytest.raises(ValidationError, match='at least 2'):
        WeatherInput(city='A')


def test_weather_city_too_long_rejected():
    with pytest.raises(ValidationError, match='at most 50'):
        WeatherInput(city='a' * 51)


@pytest.mark.parametrize('bad', ['Kyiv1', 'Київ', 'Kyiv!', "Kyiv'; DROP", '<script>'])
def test_weather_city_format_rejected(bad):
    with pytest.raises(ValidationError, match='латинські літери'):
        WeatherInput(city=bad)


@pytest.mark.parametrize('bad', [0, 8, -1])
def test_weather_days_out_of_range_rejected(bad):
    with pytest.raises(ValidationError):
        WeatherInput(city='Kyiv', days=bad)


@pytest.mark.parametrize('bad', ['3', 3.0, True, None])
def test_weather_days_must_be_strict_int(bad):
    # LLM іноді шле "3" або True — не приводимо мовчки, а відхиляємо.
    with pytest.raises(ValidationError):
        WeatherInput(city='Kyiv', days=bad)


def test_weather_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        WeatherInput(city='Kyiv', unit='F')


# ── get_weather: помилка виконання (місто відсутнє) ──────────────
def test_weather_unknown_city_raises_not_fabricates():
    # Раніше повертався дефолт 20°C — тепер явна помилка.
    with pytest.raises(CityNotFoundError, match='Доступні міста'):
        get_weather.func(city='Paris', days=1)


# ── convert_currency ─────────────────────────────────────────────
def test_currency_conversion():
    out = convert_currency.invoke({'amount': 100, 'from_currency': 'eur', 'to_currency': 'UAH'})
    assert out == '100.00 EUR = 4450.00 UAH'


def test_currency_same_code_allowed():
    out = convert_currency.invoke({'amount': 5, 'from_currency': 'UAH', 'to_currency': 'UAH'})
    assert out == '5.00 UAH = 5.00 UAH'


@pytest.mark.parametrize('bad', [0, -5])
def test_currency_non_positive_amount_rejected(bad):
    with pytest.raises(ValidationError):
        CurrencyInput(amount=bad, from_currency='USD', to_currency='UAH')


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_currency_nan_and_inf_rejected(bad):
    with pytest.raises(ValidationError):
        CurrencyInput(amount=bad, from_currency='USD', to_currency='UAH')


def test_currency_amount_too_large_rejected():
    with pytest.raises(ValidationError):
        CurrencyInput(amount=1e12, from_currency='USD', to_currency='UAH')


def test_currency_unsupported_code_rejected():
    with pytest.raises(ValidationError, match='не підтримується'):
        CurrencyInput(amount=1, from_currency='XYZ', to_currency='UAH')


@pytest.mark.parametrize('bad', ['US', 'USDD', '12A', ''])
def test_currency_bad_format_rejected(bad):
    with pytest.raises(ValidationError):
        CurrencyInput(amount=1, from_currency=bad, to_currency='UAH')


# ── get_city_info ────────────────────────────────────────────────
def test_city_info_known_city():
    assert 'валюта PLN' in get_city_info.invoke({'city': 'Warsaw'})


def test_city_info_unknown_city_rejected():
    with pytest.raises(ValidationError, match='немає в базі'):
        get_city_info.args_schema(city='Atlantis')


def test_tool_docstrings_present():
    for t in (get_weather, convert_currency, get_city_info):
        assert t.description and len(t.description) > 40
