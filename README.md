# ReAct-агент у LangGraph — травел-асистент (ДЗ 1)

> Використання ШІ під час розробки описано в [AI_USAGE.md](AI_USAGE.md).

Код проєкту розміщено в директорії `hw1_react_agent/`. Усі команди нижче виконуються з неї.

## 1. Опис проєкту
ReAct-агент на LangGraph для планування подорожей: прогноз погоди, конвертація валюти та довідка про місто.
Граф чергує вузли `agent` (LLM) і `tools` (виконання), доки LLM не дасть відповідь без tool call.
Агент має захисні механізми `max_steps`, `timeout` і детекцію зациклення, пише траєкторію у JSON
та повертає структуровану відповідь (`answer`, `confidence`, `sources`). LLM-провайдер обирається змінною `LLM_PROVIDER`.

## 2. Доменна задача
- **Домен:** подорожі
- **Що вирішує агент:** погода в містах, сума у валюті після конвертації, довідка про місто (країна, валюта, часовий пояс).
- **Інструменти (tools):**
  - `get_weather(city, days)` — прогноз погоди, `days` 1–7, `city` мінімум 2 символи
  - `convert_currency(amount, from_currency, to_currency)` — конвертація за курсом, підтримуються USD, EUR, PLN, UAH
  - `get_city_info(city)` — країна, валюта, часовий пояс; відома лише база міст із `tools.py`

Дані інструментів — mock (відтворюваність без зовнішніх API).

## 3. Архітектура
- **LLM-провайдер:** фактичний прогін — Gemini, модель `gemini-2.5-flash` (`LLM_PROVIDER=gemini`, `temperature=0.1`). Також підтримуються `gemini-3.x` (без зміни temperature), `openai`, `mistral`, `ollama`, а також `opencode` і `opencode-go` (додатковий прогін на OpenCode Go з `glm-5.3-flash`, див. розділ 5).
- **OpenCode Go:** `LLM_PROVIDER=opencode-go`, ключ `OPENCODE_API_KEY`, модель `OPENCODE_GO_MODEL` (за замовчуванням `glm-5.3-flash`). Endpoint `https://opencode.ai/inference/go/openai/v1`; запити йдуть із заголовком `x-opencode-session`. Для корпоративного проксі з власним CA вкажіть `OPENCODE_CA_BUNDLE`.
- **OpenCode (локальний конфіг):** `LLM_PROVIDER=opencode` бере провайдера й модель з `~/.config/opencode/opencode.json` (поле `model` або `OPENCODE_MODEL` у форматі `provider/model`). Підтримуються лише провайдери `@ai-sdk/openai-compatible`; baseURL береться з конфігу, або з `OPENCODE_BASE_URL`.
- **Граф:** `START → agent ⇄ tools`; `agent → formatter → END`. `formatter` викликає `with_structured_output(FinalAnswer)`.
- **Захисні механізми** (`safety.py`, `SafetyConfig`):
  - `max_steps = 10` — ліміт викликів LLM; при досягненні повертається часткова відповідь з `stop_reason="max_steps"`.
  - `timeout_s = 120` — загальний дедлайн запуску. Кожен виклик LLM виконується з лімітом часу, що лишився; при перевищенні `stop_reason="timeout"`, навіть якщо модель «висить».
  - `max_repeats = 3` — третій однаковий tool call поспіль не виконується, `stop_reason="loop"`.
  - `SafetyConfig` — Pydantic-модель: нульові або від'ємні ліміти, `max_repeats < 2` та зайві поля відхиляються на старті.
- **Обробка помилок (Pydantic):**
  - Вхід tools: `StrictInt` для `days` (рядок `"3"` і `True` не приводяться мовчки), `allow_inf_nan=False` для суми (NaN/inf відхиляються), формат коду валюти (3 літери) і назви міста (латиниця, пробіл, дефіс), `extra='forbid'`.
  - Помилка виконання tool (місто не знайдено) не повертає вигаданих даних, а йде LLM як `ToolMessage` через `ToolNode(handle_tool_errors=True)`.
  - Вигадана назва tool обробляється як помилка `ToolMessage`, граф не падає.
  - Structured output, який не проходить `FinalAnswer`, не валить граф: формується запасна відповідь з останнього тексту агента, `confidence=0.3`, `sources` — з викликаних tools, а причина пишеться в `format_error`.
  - Порожня відповідь LLM отримує явний текст-заглушку, а не порожній рядок.
  - Схема `CaseResult` перевіряє кожен запис `test_results.json` до запису у файл.
- **Логи:** `logger.py` пише `trajectory.json` (поля `step_number`, `node_name`, `input`, `output`, `tool_calls`, `timestamp`, `duration_ms`). Текст для кроку з tool call — назви tools, без сирого repr.

## 4. Інструкція запуску
Швидкий запуск через скрипти (з директорії `hw1_react_agent/`, після кроку 1 нижче):
```bash
bash scripts/setup.sh          # .venv (Python 3.13), залежності, .env з .env.example
bash scripts/run.sh test       # офлайн-тести (86 тестів)
bash scripts/run.sh demo       # демо захисних механізмів → safety_trajectory.json
bash scripts/run.sh live       # тест-кейси на реальному LLM (LLM_PROVIDER з .env) → test_results.json
bash scripts/package.sh Прізвище   # архів HW1_<Прізвище>.zip поруч із репозиторієм
```
Потрібен Python 3.13: з `python3` 3.15 залежності не встановлюються (немає wheel для `onnxruntime`). Для іншої версії: `PYTHON=python3 bash scripts/setup.sh`.

Ручний варіант:
1. Клонувати репозиторій і перейти в директорію проєкту:
   ```bash
   git clone https://github.com/oleksandr-opopov/goit-aad-hw-02.git
   cd goit-aad-hw-02/hw1_react_agent
   ```
2. Створити середовище і встановити залежності:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   # або як пакет з dev-залежностями (pytest):
   pip install -e ".[dev]"
   ```
3. Налаштувати `.env` (шаблон у `.env.example`, файл не потрапляє в git):
   ```bash
   cp .env.example .env   # заповніть LLM_PROVIDER і ключ провайдера
   ```
4. Офлайн-тести (без API і мережі): tools, захисні механізми, обробка помилок, схеми:
   ```bash
   python -m pytest -q test_tools.py test_safety.py test_results_schema.py
   ```
5. Демонстрація захисних механізмів (scripted LLM, без API; створює `safety_trajectory.json`):
   ```bash
   python demo_safety.py
   ```
   Очікуваний вивід:
   ```
   DEMO-max_steps: stop_reason=max_steps, steps=3, tool_calls=3
     → Досягнуто ліміт кроків (3). Часткова відповідь.
   DEMO-timeout: stop_reason=timeout, steps=3, tool_calls=3
     → Перевищено ліміт часу (1.0 с) під час виклику LLM.
   DEMO-loop: stop_reason=loop, steps=2, tool_calls=2
     → Виявлено зациклення: агент повторює той самий виклик tool.
   ```
6. Прогін тест-кейсів на реальному LLM (створює `trajectory.json` і `test_results.json`):
   ```bash
   LLM_PROVIDER=gemini GOOGLE_API_KEY=... python test_runner.py
   ```

## 5. Результати тестування
Офлайн-тести: **86 з 86 пройдено** (`test_tools.py`, `test_safety.py`, `test_results_schema.py`).

Основний прогін на реальному LLM: `LLM_PROVIDER=gemini`, модель `gemini-2.5-flash`. Дані з `test_results.json`:

| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус | Tools / ключові слова |
|---------|------------|--------|------------|---------|--------|----------------------|
| TC-001 | simple | 2 | get_weather × 1 | 7884 | ✅ success | ✅ / ✅ |
| TC-002 | medium | 2 | get_weather × 2 | 7730 | ✅ success | ✅ / ✅ |
| TC-003 | complex | 2 | convert_currency + get_city_info | 7670 | ✅ success | ✅ / ✅ |
| TC-004 | complex | 2 | get_weather × 1 | 9351 | ✅ success | ✅ / ✅ |
| TC-005 | edge (невалідне місто) | 1 | — | 7606 | ✅ success | ✅ / ✅ |

«Кроків» — кількість викликів LLM у вузлі `agent`; виклик `formatter` (structured output) не враховано.

Жоден кейс не завершився через `max_steps`, `timeout` чи зациклення, і `format_error` порожній у всіх (structured output пройшов валідацію `FinalAnswer`).

Попередній прогін на OpenCode Go (`glm-5.3-flash`), для порівняння: TC-001 5793 мс, TC-002 6694, TC-003 5337, TC-004 9102, TC-005 3284; усі `success`, tools і ключові слова збігалися. Його файли замінено основним прогоном.

**Інші моделі в OpenCode Go (перевірка 2026-12-20).** Каталог `/v1/models` і пробний запит показали:
- `claude-opus-5-5` — не входить до OpenCode Go (сервер: «Model claude-opus-5-5 isn't included in OpenCode Go»);
- `mistral-large-latest` — не входить до OpenCode Go; прогін Mistral потребує окремого `MISTRAL_API_KEY` (`LLM_PROVIDER=mistral`);
- `claude-haiku-5-5` — єдина Claude-модель у каталозі, прогін виконано (нижче). Спершу TLS-з'єднання перехоплювалось корпоративним Zscaler, тому прогін був заблокований; після відключення VPN він пройшов із повною перевіркою сертифіката.

**Прогін `gemini-4-helium` через Gemini API** (`LLM_PROVIDER=gemini`, дані з `test_results_gemini-4-helium.json`):

| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус | Tools / ключові слова |
|---------|------------|--------|------------|---------|--------|----------------------|
| TC-001 | simple | 2 | get_weather × 1 | 17714 | ✅ success | ✅ / ✅ |
| TC-002 | medium | 2 | get_weather × 2 | 13340 | ✅ success | ✅ / ✅ |
| TC-003 | complex | 2 | convert_currency + get_city_info | 5874 | ✅ success | ✅ / ✅ |
| TC-004 | complex | 2 | get_weather × 1 | 80293 | ✅ success | ✅ / ✅ |
| TC-005 | edge (невалідне місто) | 2 | get_weather × 1 (помилка валідації) | 11527 | ✅ success | ❌ / ✅ |

У TC-005 агент викликав `get_weather` з містом `"X"`, Pydantic відхилив вхід (`city` має бути ≥ 2 символи), і агент попросив уточнити місто. Це коректна обробка помилки валідації, але очікування ДЗ — не викликати tool взагалі, тому `expected_tools_match=false`. TC-004 займає 80 с через повтор після 429 `RESOURCE_EXHAUSTED` (`transient error, sleeping 30s`), тобто час включає очікування квоти.

Інші Gemini 4 моделі: `gemini-4-argon` повертає 404 («no longer available to new users»), `gemini-4-carbon` і `gemini-4-neon` — 429 (квота), `gemini-4-hydrogen` — 503 (перевантаження). Їх прогін не виконано, файли не збережено.

**Прогін `claude-haiku-5-5` через OpenCode Go** (`LLM_PROVIDER=opencode-go`, дані з `test_results_claude-haiku-5-5.json`):

| Test ID | Складність | Кроків | Tool calls | Час, мс | Статус | Tools / ключові слова |
|---------|------------|--------|------------|---------|--------|----------------------|
| TC-001 | simple | 2 | get_weather × 1 | 4266 | ✅ success | ✅ / ✅ |
| TC-002 | medium | 2 | get_weather × 2 | 3623 | ✅ success | ✅ / ✅ |
| TC-003 | complex | 2 | convert_currency + get_city_info | 3639 | ✅ success | ✅ / ❌ |
| TC-004 | complex | 2 | get_weather × 1 | 7332 | ✅ success | ✅ / ✅ |
| TC-005 | edge (невалідне місто) | 1 | — | 3069 | ✅ success | ✅ / ✅ |

Порівняно з Gemini: tools обрано однаково в усіх 5 кейсах. TC-003 має `expected_keywords_match=false`, бо модель написала «4 450,00» з пробілом, а перевірка шукає `4450`. Сума правильна, тож це хиба перевірки ключових слів, а не помилка агента. TC-001 відповідь коротша і без порад про одяг. TC-004 містить ті самі поради про «прохолодний вечір», яких немає в даних tools. Час на Haiku 3–7 с, на Gemini 7.6–9.4 с.

## 6. Аналіз результатів

**Чи правильно агент обирав tools?** Так, у всіх 5 кейсах. Tools і аргументи збігаються з очікуваними: один виклик `get_weather` для TC-001, два для TC-002, `convert_currency` + `get_city_info` для TC-003, `get_weather` для TC-004. Для TC-005 агент не викликав tool і попросив назву міста, що правильно для міста "X".

**Де агент помилявся і чому?** Вибір tools помилок не має, але текст відповіді іноді виходить за межі даних tools. У TC-004 (`trajectory.json`, запуск TC-004, крок 2) агент пише про «прохолодний вечір» і радить светр або кардиган, хоча `get_weather` повертає лише `Odesa: 18°C, Сонячно` без вечірньої температури. Це порада не з результатів tools, і промпт її не відсіяв. У TC-001 відповідь коротка і без вигаданих порад. Автоматичної перевірки на такі відхилення в ДЗ немає, тож їх видно лише під час читання відповідей.

**Кроки: simple vs complex.** Кожен кейс з tool call завершився за 2 виклики LLM (agent → tools → agent → formatter), незалежно від складності. TC-003 з двома різними tools викликав їх в одному повідомленні (паралельні tool calls), тому кроків не більше. Лінійної залежності від складності в цьому наборі немає: для неї потрібні послідовні залежні виклики.

**Чи досягав агент max_steps або timeout?** Ні. Найбільше кроків було 2 при ліміті 10, а найдовший запуск — 9.4 с при ліміті 120 с. Механізми на реальних запитах не спрацювали; їхню роботу показують `test_safety.py` на scripted LLM і `demo_safety.py`. Щодо впливу `max_steps` на результат: на жодному з 5 кейсів ліміт 10 викликів не обмежив відповідь, бо найбільше 2 виклики LLM. Ліміт вплинув би лише на запит, де модель робить понад 10 послідовних викликів, і тоді відповідь була б частковою з `stop_reason="max_steps"`.

**Залежність часу виконання від складності.** Слабка. На Gemini всі 5 кейсів займають 7.6–9.4 с, включно з TC-005 без tool call. Кожен виклик LLM має сталу затримку близько 3–4 с, а кількість викликів однакова для всіх кейсів. Тому час визначається кількістю викликів LLM, а не кількістю tools чи складністю запиту. Попередній прогін на OpenCode Go був швидшим (3.3–9.1 с), що також показує залежність від провайдера більшу, ніж від складності.

**Випадки, коли агент НЕ використав tool, хоч мав би.** У поточному прогоні таких немає. TC-005 — коректна відмова, бо місто не названо. У раннього прогону на Gemini (`gemini-2.5-flash`, до змін промпту) агент у TC-002 відмовлявся порівнювати міста і не викликав tool взагалі. Це була поведінка, пов'язана з формулюванням промпту, а не з відсутністю tool.

**Примітка до логування.** Крок `agent` з tool call пише назви tools (`tool_calls: get_weather`), а не сирий repr. Раніше repr з'являвся, коли контент повідомлення був порожній.

## 7. Висновки та обмеження
- **Що працює добре:** валідація входів tools, max_steps, timeout (включно з повільним викликом LLM), детекція зациклення, неправильні tools від LLM, невалідний structured output і схема результатів перевірені офлайн (`test_safety.py`, `test_tools.py`, `test_results_schema.py`). На реальному Gemini 5 з 5 кейсів завершилися `success` з коректними tools і ключовими словами.
- **Що виправлено:**
  - `get_weather` більше не вигадує погоду для невідомих міст (раніше дефолт 20°C); повертається помилка «не знайдено» з переліком доступних міст.
  - Timeout обмежує сам виклик LLM, а не лише перевірку між кроками.
  - Рядки з tool call більше не містять необроблені дані у траєкторії.
  - `SafetyConfig`, вхідні дані tools і результати тепер валідуються Pydantic зі строгими типами.
  - Для тимчасових помилок (квота, обрив з'єднання, таймаут) тест-раннер робить повтор із паузою.
- **Відомі обмеження:**
  - Потік, що перевищив timeout, не можна зупинити примусово: він лишається у фоні до завершення запиту до API, але граф не чекає на нього.
  - Поради («одяг», «парасолька») не перевіряються автоматично: промпт вимагає опиратись лише на результати tools, але відповідність це не гарантує (див. TC-004).
  - Детекція зациклення порівнює точні аргументи, тому варіації одного запиту її обходять (їх ловить `max_steps`).
  - Для Gemini 3.x і 4.x `make_llm` не передає temperature (значення нижче 1.0 можуть спричиняти зациклення); для `gemini-2.5-flash` — `temperature=0.1`. Прогін на `gemini-3.8-flash` (free tier) дав 4 з 5 кейсів зі `stop_reason="timeout"`: один виклик моделі займав 50–220 с. Це реальна демонстрація timeout, але не придатний результат для аналізу.
  - Mock-дані замість реальних API для локальної перевірки ємуляції відповідей від LLM.

## 8. Структура файлів (директорія `hw1_react_agent/`)
- `scripts/` — `setup.sh` (середовище), `run.sh` (test / demo / live), `package.sh` (архів здачі)
- `tools.py` — Pydantic-схеми, валідатори та tools
- `agent.py` — LangGraph граф, `FinalAnswer`, `run_agent`, `make_llm`, дедлайн на виклик LLM
- `safety.py` — `SafetyConfig` (Pydantic), `call_key`, `is_loop`, `is_timed_out`
- `logger.py` — `TrajectoryLogger`, збереження `trajectory.json`
- `test_tools.py` — unit-тести tools: межі, строгі типи, NaN/inf, формат кодів
- `test_safety.py` — max_steps, timeout (включно з повільним LLM), loop, помилки tools, fallback structured output, конфігурація провайдерів (scripted LLM)
- `test_results_schema.py` — схема `CaseResult`, перевірка `test_results.json` і `trajectory.json`
- `test_runner.py` — тест-кейси, `test_results.json`, `trajectory.json`
- `demo_safety.py` — демонстрація max_steps, timeout, loop → `safety_trajectory.json`
- `requirements.txt` — залежності
- `pyproject.toml` — метадані проєкту, залежності та конфіг pytest (альтернатива `requirements.txt`)
- `.env.example` — шаблон змінних середовища (`.env` не комітиться)
- `COMPARE.md` — порівняння моделей (`gemini-2.5-flash`, `claude-haiku-5-5`, `gemini-4-helium`)
- `trajectory.json`, `test_results.json` — генеруються `test_runner.py` (основний прогін, Gemini)
- `trajectory_{model}.json`, `test_results_{model}.json` — копії результатів для кожної моделі: `gemini-2.5-flash`, `claude-haiku-5-5`, `gemini-4-helium`
