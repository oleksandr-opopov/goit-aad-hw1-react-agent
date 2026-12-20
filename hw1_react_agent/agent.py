"""Завдання 2. ReAct-агент у LangGraph: цикл agent → tools → agent.

Граф:
    START → agent ──(tool_calls)──→ tools → agent
              │
              └──(відповідь без tool_calls, або зупинка)──→ formatter → END

Захисні механізми (Завдання 3) вбудовані в вузол agent:
max_steps, timeout (включно з дедлайном на сам виклик LLM) та детекцію зациклення.
"""

import json
import operator
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, TypeVar
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field, ValidationError

from logger import TrajectoryLogger
from safety import SafetyConfig, call_key, is_loop, is_timed_out
from tools import TOOLS

# Змінні з .env (поруч з цим файлом). Уже встановлені в оточенні значення не перезаписуються.
load_dotenv(Path(__file__).with_name('.env'))

SYSTEM_PROMPT = (
    'Ти асистент з планування подорожами. Відповідай українською. Для погоди, валюти та інформації про місто '
    'використовуй надані інструменти і не вигадуй дані, яких немає в результатах tools. '
    'Якщо tool повернув помилку — повідом її користувачу або виправ параметри. '
    'Поради (одяг, парасолька тощо) роби лише на основі результатів tools.'
)
FORMAT_INSTRUCTION = (
    'Сформуй фінальну відповідь користувачу у структурованому форматі: '
    'answer — текст відповіді, confidence — впевненість від 0 до 1, '
    'sources — назви інструментів, результати яких ти використав.'
)
EMPTY_ANSWER_TEXT = 'Не вдалося сформувати відповідь. Спробуйте переформулювати запит.'
T = TypeVar('T')


# ── Structured output ────────────────────────────────────────────
class FinalAnswer(BaseModel):
    """Структурована фінальна відповідь агента."""

    answer: str = Field(min_length=1, description='Текст відповіді користувачу')
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False,
                              description='Впевненість у відповіді, від 0 до 1')
    sources: list[str] = Field(default_factory=list, description='Назви tools, з яких взято дані')


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    started_at: float
    call_history: Annotated[list, operator.add]  # ключі викликів tools для детекції зациклення
    stop_reason: str | None                       # None | 'max_steps' | 'timeout' | 'loop'
    final: dict | None
    format_error: str | None                      # чому довелося падати на запасний варіант


class LLMTimeoutError(TimeoutError):
    """LLM не відповів у межах дедлайну запуску."""


def _with_deadline(fn: Callable[[], T], seconds: float) -> T:
    """Виконує fn з лімітом часу. Потік-таймаут не можна вбити, тож він лишається фоном, але не блокує граф."""
    if seconds <= 0:
        raise LLMTimeoutError('Дедлайн запуску вже минув')
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=seconds)
    except FutureTimeoutError as e:
        raise LLMTimeoutError(f'LLM не відповів за {seconds:.1f} с') from e
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _opencode_llm():
    """Модель з конфігу OpenCode (~/.config/opencode/opencode.json).

    Беремо провайдера і модель з `model` ("provider/model") або з OPENCODE_MODEL, а baseURL — з
    провайдера в конфігу. Працює для провайдерів `@ai-sdk/openai-compatible` (OpenAI-сумісний API).
    Перевизначення: OPENCODE_BASE_URL, OPENCODE_API_KEY.
    """
    from langchain_openai import ChatOpenAI

    cfg_path = Path(os.getenv('OPENCODE_CONFIG', Path.home() / '.config' / 'opencode' / 'opencode.json'))
    if not cfg_path.exists():
        raise ValueError(f'Немає конфігу OpenCode: {cfg_path}')
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    ref = os.getenv('OPENCODE_MODEL') or cfg.get('model', '')
    if '/' not in ref:
        raise ValueError(f'Модель OpenCode має формат "provider/model", отримано: {ref!r}')
    provider_id, model_id = ref.split('/', 1)
    prov = cfg.get('provider', {}).get(provider_id)
    if prov is None:
        raise ValueError(f'Провайдера {provider_id!r} немає в {cfg_path}')
    if prov.get('npm') != '@ai-sdk/openai-compatible':
        raise ValueError(f'Провайдер {provider_id!r} не OpenAI-сумісний ({prov.get("npm")}); підтримується лише openai-compatible')

    options = prov.get('options', {})
    base_url = os.getenv('OPENCODE_BASE_URL') or options.get('baseURL')
    api_key = os.getenv('OPENCODE_API_KEY') or options.get('apiKey') or 'not-needed'
    return ChatOpenAI(model=model_id, base_url=base_url, api_key=api_key, temperature=0.1)


OPENCODE_GO_BASE_URL = 'https://opencode.ai/inference/go/openai/v1'


def _opencode_go_llm():
    """OpenCode Go (підписка OpenCode): OpenAI-сумісний endpoint, ключ з OPENCODE_API_KEY.

    Модель — id з каталогу Go, наприклад glm-5.3-flash (без префікса opencode-go/).
    Каталог: https://opencode.ai/inference/go/v1/models
    """
    import uuid

    import httpx
    from langchain_openai import ChatOpenAI

    api_key = os.getenv('OPENCODE_API_KEY')
    if not api_key:
        raise ValueError('Не задано OPENCODE_API_KEY (додайте в .env)')

    # У корпоративній мережі TLS може перехоплювати проксі (Zscaler) з власним CA.
    # Вкажіть PEM з корпоративним root CA у OPENCODE_CA_BUNDLE. Перевірка TLS не вимикається.
    ca_bundle = os.getenv('OPENCODE_CA_BUNDLE')
    if ca_bundle and not Path(ca_bundle).is_file():
        raise ValueError(f'OPENCODE_CA_BUNDLE вказує на неіснуючий файл: {ca_bundle}')
    http_client = httpx.Client(verify=ca_bundle) if ca_bundle else None

    return ChatOpenAI(
        model=os.getenv('OPENCODE_GO_MODEL', 'glm-5.3-flash'),
        base_url=OPENCODE_GO_BASE_URL,
        api_key=api_key,
        temperature=0.1,
        # Go вимагає заголовок сесії, інакше відповідає 400 MissingSessionID.
        default_headers={'x-opencode-session': str(uuid.uuid4())},
        http_client=http_client,
    )


def make_llm(provider: str | None = None):
    """Створює chat-модель обраного провайдера. Імпорти ледачі — ставимо лише потрібний пакет."""
    provider = (provider or os.getenv('LLM_PROVIDER', 'gemini')).lower()
    if provider == 'opencode':
        return _opencode_llm()
    if provider == 'opencode-go':
        return _opencode_go_llm()
    if provider == 'gemini':
        from langchain_google_genai import ChatGoogleGenerativeAI
        if not (os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')):
            raise ValueError('Не задано GOOGLE_API_KEY (додайте в .env)')
        model = os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')
        # Для Gemini 3.x temperature не змінюємо: значення < 1.0 можуть спричиняти зациклення.
        if model.startswith(('gemini-3', 'gemini-4')):
            return ChatGoogleGenerativeAI(model=model)
        return ChatGoogleGenerativeAI(model=model, temperature=0.1)
    if provider == 'openai':
        if not os.getenv('OPENAI_API_KEY'):
            raise ValueError('Не задано OPENAI_API_KEY (додайте в .env)')
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.getenv('OPENAI_MODEL', 'gpt-4.1'), temperature=0.1)
    if provider == 'mistral':
        if not os.getenv('MISTRAL_API_KEY'):
            raise ValueError('Не задано MISTRAL_API_KEY (додайте в .env)')
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(model=os.getenv('MISTRAL_MODEL', 'mistral-large-latest'), temperature=0.1)
    if provider == 'ollama':
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv('OLLAMA_MODEL', 'llama3.1'), temperature=0.1)
    raise ValueError(f'Невідомий провайдер: {provider!r}. Доступні: gemini, openai, mistral, ollama, opencode, opencode-go')


def _text(msg: BaseMessage) -> str:
    """Текст повідомлення. Gemini повертає content списком частин — беремо лише текстові."""
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(p.get('text', '') for p in content if isinstance(p, dict))
    return str(content)


def _tool_names(msg: AIMessage) -> list[str]:
    return [c['name'] for c in (msg.tool_calls or [])]


def build_graph(llm: Any, tools: list[BaseTool], cfg: SafetyConfig, logger: TrajectoryLogger):
    """Будує та компілює граф для одного запуску (logger прив'язується замиканням)."""
    llm_with_tools = llm.bind_tools(tools)
    structured_llm = llm.with_structured_output(FinalAnswer)
    # handle_tool_errors: будь-яка помилка tool (зокрема Pydantic і LookupError) повертається LLM
    # як ToolMessage, а не валить граф.
    tool_node = ToolNode(tools, handle_tool_errors=True)

    def _remaining(state: AgentState) -> float:
        return cfg.timeout_s - (time.monotonic() - state['started_at'])

    def _stop(reason: str, text: str, step: int) -> dict:
        logger.log_step(step, 'agent', '', text)
        return {'messages': [AIMessage(content=text)], 'stop_reason': reason}

    def agent_node(state: AgentState) -> dict:
        step = state['step_count'] + 1
        if is_timed_out(state['started_at'], time.monotonic(), cfg.timeout_s):
            return _stop('timeout', f'Перевищено ліміт часу ({cfg.timeout_s} с). Часткова відповідь.', step)
        if state['step_count'] >= cfg.max_steps:
            return _stop('max_steps', f'Досягнуто ліміт кроків ({cfg.max_steps}). Часткова відповідь.', step)

        t0 = time.monotonic()
        try:
            response = _with_deadline(lambda: llm_with_tools.invoke(state['messages']), _remaining(state))
        except LLMTimeoutError:
            return _stop('timeout', f'Перевищено ліміт часу ({cfg.timeout_s} с) під час виклику LLM.', step)
        duration = int((time.monotonic() - t0) * 1000)

        calls = response.tool_calls or []
        keys = [call_key(c['name'], c['args']) for c in calls]
        if calls and is_loop(state['call_history'] + keys, cfg.max_repeats):
            # Той самий виклик повторився max_repeats разів поспіль — не виконуємо його.
            return _stop('loop', 'Виявлено зациклення: агент повторює той самий виклик tool.', step)

        # У траєкторії — текст відповіді, а для виклику tools — їхні назви (без сирого repr).
        output = _text(response) or f'tool_calls: {", ".join(_tool_names(response))}'
        logger.log_step(
            step, 'agent', _text(state['messages'][-1]), output,
            tool_calls=[{'name': c['name'], 'args': c['args']} for c in calls],
            duration_ms=duration,
        )
        return {'messages': [response], 'step_count': step, 'call_history': keys}

    def tools_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        out = tool_node.invoke(state)
        duration = int((time.monotonic() - t0) * 1000)
        logger.log_step(
            state['step_count'], 'tools', _text(state['messages'][-1]),
            ' | '.join(_text(m) for m in out['messages']), duration_ms=duration,
        )
        return out

    def formatter_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        last_text = _text(state['messages'][-1]).strip()
        used_tools = [c['name'] for m in state['messages'] if isinstance(m, AIMessage)
                      for c in (m.tool_calls or [])]
        format_error = None

        if state['stop_reason']:
            final = FinalAnswer(answer=last_text or EMPTY_ANSWER_TEXT, confidence=0.0, sources=[])
        else:
            try:
                final = _with_deadline(
                    lambda: structured_llm.invoke(state['messages'] + [HumanMessage(content=FORMAT_INSTRUCTION)]),
                    max(_remaining(state), 0.001),
                )
                if not isinstance(final, FinalAnswer):
                    raise TypeError(f'очікувався FinalAnswer, отримано {type(final).__name__}')
            except (ValidationError, TypeError, ValueError, LLMTimeoutError) as e:
                # Запасний варіант: структурований вивід не вдався — беремо останній текст агента.
                format_error = f'{type(e).__name__}: {str(e)[:200]}'
                final = FinalAnswer(
                    answer=last_text or EMPTY_ANSWER_TEXT,
                    confidence=0.3 if last_text else 0.0,
                    sources=sorted(set(used_tools)),
                )

        logger.log_step(state['step_count'], 'formatter', format_error or '', final.model_dump_json(),
                        duration_ms=int((time.monotonic() - t0) * 1000))
        return {'final': final.model_dump(), 'format_error': format_error}

    def route_after_agent(state: AgentState) -> Literal['tools', 'formatter']:
        if state['stop_reason']:
            return 'formatter'
        last = state['messages'][-1]
        return 'tools' if getattr(last, 'tool_calls', None) else 'formatter'

    graph = StateGraph(AgentState)
    graph.add_node('agent', agent_node)
    graph.add_node('tools', tools_node)
    graph.add_node('formatter', formatter_node)
    graph.add_edge(START, 'agent')
    graph.add_conditional_edges('agent', route_after_agent)
    graph.add_edge('tools', 'agent')
    graph.add_edge('formatter', END)
    return graph.compile()


def run_agent(query: str, llm: Any, cfg: SafetyConfig | None = None,
              tools: list[BaseTool] | None = None, run_id: str = 'run') -> dict:
    """Запускає агента на одному запиті. Повертає фінальну відповідь, причину зупинки і траєкторію."""
    if not query or not query.strip():
        raise ValueError('Порожній запит користувача')
    cfg = cfg or SafetyConfig()
    tools = tools or TOOLS
    logger = TrajectoryLogger(run_id, query)
    app = build_graph(llm, tools, cfg, logger)
    state = app.invoke(
        {
            'messages': [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=query)],
            'step_count': 0,
            'started_at': time.monotonic(),
            'call_history': [],
            'stop_reason': None,
            'final': None,
            'format_error': None,
        },
        # Запас для циклу agent↔tools + formatter; сам ліміт кроків тримає max_steps.
        config={'recursion_limit': 2 * cfg.max_steps + 10},
    )
    tool_names = [c['name'] for m in state['messages'] if isinstance(m, AIMessage)
                  for c in (m.tool_calls or [])]
    return {
        'final': state['final'],
        'stop_reason': state['stop_reason'],
        'format_error': state['format_error'],
        'steps': state['step_count'],
        'tool_calls': tool_names,
        'logger': logger,
    }
