"""Завдання 1. Інструменти (tools) з Pydantic v2 схемами та валідацією.

Доменна задача: травел-асистент (погода, валюта, інформація про місто).
Дані — mock, щоб ДЗ було відтворюваним без зовнішніх API.

Принцип: некоректний вхід відхиляється ДО виконання tool через Pydantic
(типи — strict, діапазони — Field, бізнес-правила — field_validator).
Помилки виконання (наприклад, місто не знайдено) піднімаються як
CityNotFoundError — ToolNode повертає їх LLM як ToolMessage, а не валить граф.
"""

import re
from typing import Annotated

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

# ── Mock-дані ────────────────────────────────────────────────────
WEATHER_DATA = {
    'Kyiv': {'temp': 15, 'condition': 'Хмарно'},
    'Lviv': {'temp': 12, 'condition': 'Дощ'},
    'Odesa': {'temp': 18, 'condition': 'Сонячно'},
}

# Курс до бази UAH (умовні значення для ДЗ).
RATES_TO_UAH = {'UAH': 1.0, 'USD': 41.2, 'EUR': 44.5, 'PLN': 10.3}

CITY_INFO = {
    'Kyiv': {'country': 'Україна', 'currency': 'UAH', 'timezone': 'Europe/Kyiv'},
    'Lviv': {'country': 'Україна', 'currency': 'UAH', 'timezone': 'Europe/Kyiv'},
    'Odesa': {'country': 'Україна', 'currency': 'UAH', 'timezone': 'Europe/Kyiv'},
    'Warsaw': {'country': 'Польща', 'currency': 'PLN', 'timezone': 'Europe/Warsaw'},
}

# Назва міста: латиниця, пробіли та дефіс (Kyiv, New York, Ivano-Frankivsk).
CITY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z\- ]*[A-Za-z]$")
MAX_AMOUNT = 1_000_000_000.0


class CityNotFoundError(LookupError):
    """Місто відсутнє в даних. Повідомлення іде LLM, тож пишемо його зрозуміло."""


# ── Tool 1: погода ───────────────────────────────────────────────
class WeatherInput(BaseModel):
    """Параметри запиту прогнозу погоди."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')

    city: str = Field(
        min_length=2, max_length=50,
        description='Назва міста англійською, наприклад "Kyiv"',
    )
    # StrictInt: "3" (рядок) і True (bool) відхиляються, а не мовчки приводяться.
    days: StrictInt = Field(default=1, ge=1, le=7, description='Кількість днів прогнозу, від 1 до 7')

    @field_validator('city')
    @classmethod
    def city_format(cls, v: str) -> str:
        if not CITY_PATTERN.fullmatch(v):
            raise ValueError(
                'Назва міста має містити лише латинські літери, пробіли або дефіс, '
                f'наприклад "Kyiv"; отримано {v!r}'
            )
        return v


@tool(args_schema=WeatherInput)
def get_weather(city: str, days: int = 1) -> str:
    """Отримати прогноз погоди для міста.

    Використовуй, коли користувач питає про погоду, температуру або
    умови в конкретному місті. Не використовуй для порівняння валют
    чи інформації про місто — для цього є інші інструменти.
    Якщо місто не знайдено, інструмент поверне помилку — не вигадуй погоду.

    Args:
        city: Назва міста англійською (наприклад, "Kyiv").
        days: Кількість днів прогнозу, від 1 до 7.

    Returns:
        Рядок з прогнозом погоди.
    """
    if city not in WEATHER_DATA:
        raise CityNotFoundError(
            f'Погоду для міста {city!r} не знайдено. Доступні міста: {", ".join(WEATHER_DATA)}'
        )
    data = WEATHER_DATA[city]
    return f'{city}: {data["temp"]}°C, {data["condition"]} (прогноз на {days} дн.)'


# ── Tool 2: конвертація валюти ───────────────────────────────────
CurrencyCode = Annotated[str, Field(min_length=3, max_length=3, pattern=r'^[A-Za-z]{3}$')]


class CurrencyInput(BaseModel):
    """Параметри конвертації валюти."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')

    # allow_inf_nan=False: NaN і inf не можуть пройти як сума.
    amount: float = Field(gt=0, le=MAX_AMOUNT, allow_inf_nan=False,
                          description='Сума для конвертації, більша за 0')
    from_currency: CurrencyCode = Field(description='Код валюти-джерела, ISO 4217: USD, EUR, PLN, UAH')
    to_currency: CurrencyCode = Field(description='Код цільової валюти, ISO 4217: USD, EUR, PLN, UAH')

    @field_validator('from_currency', 'to_currency')
    @classmethod
    def currency_supported(cls, v: str) -> str:
        code = v.upper()
        if code not in RATES_TO_UAH:
            raise ValueError(f'Валюта {v!r} не підтримується. Доступні: {", ".join(RATES_TO_UAH)}')
        return code


@tool(args_schema=CurrencyInput)
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Конвертувати суму з однієї валюти в іншу за курсом.

    Використовуй, коли користувач питає, скільки буде сума в іншій валюті.
    Не використовуй для прогнозу погоди.

    Args:
        amount: Сума для конвертації (більша за 0).
        from_currency: Код валюти-джерела (наприклад, "EUR").
        to_currency: Код цільової валюти (наприклад, "UAH").

    Returns:
        Рядок з результатом конвертації.
    """
    src, dst = from_currency.upper(), to_currency.upper()
    result = amount * RATES_TO_UAH[src] / RATES_TO_UAH[dst]
    return f'{amount:.2f} {src} = {result:.2f} {dst}'


# ── Tool 3: інформація про місто ─────────────────────────────────
class CityInfoInput(BaseModel):
    """Параметри запиту інформації про місто."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')

    city: str = Field(description='Назва міста англійською, наприклад "Warsaw"')

    @field_validator('city')
    @classmethod
    def city_known(cls, v: str) -> str:
        if v not in CITY_INFO:
            raise ValueError(f'Місто {v!r} немає в базі. Доступні: {", ".join(CITY_INFO)}')
        return v


@tool(args_schema=CityInfoInput)
def get_city_info(city: str) -> str:
    """Отримати довідкову інформацію про місто: країну, валюту, часовий пояс.

    Використовуй, коли користувач питає про країну міста, його валюту або
    часовий пояс. Не використовуй для погоди.

    Args:
        city: Назва міста англійською (наприклад, "Warsaw").

    Returns:
        Рядок з довідковою інформацією про місто.
    """
    info = CITY_INFO[city]
    return f'{city}: країна {info["country"]}, валюта {info["currency"]}, часовий пояс {info["timezone"]}'


TOOLS = [get_weather, convert_currency, get_city_info]
