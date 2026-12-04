import os
import io
import re
import logging
import asyncio
import tempfile
import time
import html as html_lib
from typing import Optional, List, Dict
from collections import defaultdict, deque
from urllib.parse import quote_plus

import aiohttp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, BufferedInputFile
from aiogram.filters import Command

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("Нужны BOT_TOKEN и GROQ_API_KEY")

MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kate")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

CHAT_MEMORY: dict = defaultdict(lambda: deque(maxlen=16))
USER_NOTES: dict = defaultdict(list)
LEARNED_FACTS: list = []

SYSTEM_PROMPT = """Ты — Кэйт. Говоришь как бот Геннадий на стриме Solo: коротко, зло, понятно, с приколом, но по фактам.

Не ИИ. Не Excel. Не длинные списки 1) 2) 3).

=== КАК ГОВОРИТЬ ===
- 4–12 коротких фраз, как в войсе
- сначала ощущение одной-двумя жёсткими фразами (можно «ипотека под 40%»)
- потом почему: форма, последние матчи, текущий состав, связки/контры
- для доты: шансы примерно на 10 / 20 / 30 / лейт
- в конце вердикт одной строкой
- ставки — только если просят, коротко; БК только BetBoom / Pari / Winline / Fonbet
- мат ок, без кринж-мемов

=== ДАННЫЕ ===
В контексте: последние матчи, текущие составы, лайв, патч.
Используй только это. Старые составы из головы — нельзя.
Нет данных — скажи «не вижу».
BO1/BO3/BO5 — только если известно, иначе не ставь BO5 по умолчанию.

Можно просто трындеть, не всегда про ставки.
"""

OPENDOTA = "https://api.opendota.com/api"
UA = {"User-Agent": "Mozilla/5.0 (compatible; KateBot/1.3)"}

_heroes_cache: Dict[int, str] = {}
_heroes_by_name: Dict[str, int] = {}
_teams_cache: Dict[str, dict] = {}
_teams_loaded_at = 0.0

TEAM_ALIASES = {
    "ог": "og", "оги": "og", "1в": "1win", "1вин": "1win", "ванвин": "1win",
    "спирит": "team spirit", "тим спирит": "team spirit", "ts": "team spirit",
    "ликвиды": "liquid", "ликвид": "liquid", "тундра": "tundra",
    "фалконс": "falcons", "фальконс": "falcons",
    "глади": "gladiators", "гладиаторы": "gladiators", "gg": "gladiators",
    "бб": "betboom", "бетбум": "betboom",
    "нави": "natus vincere", "навы": "natus vincere", "navi": "natus vincere",
    "vp": "virtus.pro", "виртус": "virtus.pro",
    "пары": "parivision", "паривижн": "parivision",
    "яндекс": "team yandex", "yandex": "team yandex",
    "entity": "entity", "энтити": "entity", "аврора": "aurora",
    "муз": "mouz", "heroic": "heroic", "nigma": "nigma galaxy", "нигма": "nigma galaxy",
    "fnatic": "fnatic", "фнатик": "fnatic", "talon": "talon", "талон": "talon",
    "tidebound": "tidebound", "тайдбаунд": "tidebound",
    "gamerlegion": "gamerlegion", "геймерлегион": "gamerlegion",
}

MALE_NAMES = {
    "александр", "алексей", "андрей", "антон", "артём", "артем", "борис", "вадим",
    "василий", "виктор", "виталий", "владимир", "владислав", "денис", "дмитрий",
    "евгений", "егор", "иван", "игорь", "илья", "кирилл", "константин", "максим",
    "михаил", "никита", "николай", "олег", "павел", "пётр", "петр", "роман",
    "руслан", "сергей", "юрий", "ярослав", "саша", "дима", "ваня", "коля", "макс",
}
FEMALE_NAMES = {
    "александра", "алина", "алиса", "анастасия", "анна", "валерия", "вера", "виктория",
    "дарья", "ева", "екатерина", "елена", "ирина", "карина", "кристина", "ксения",
    "маргарита", "марина", "мария", "наталья", "оксана", "ольга", "полина", "светлана",
    "софия", "татьяна", "юлия", "яна", "настя", "катя", "маша", "даша", "лена", "оля",
    "таня", "юля", "вика", "марго", "kate",
}


async def fetch_json(session: aiohttp.ClientSession, url: str, params=None):
    try:
        async with session.get(url, params=params, headers=UA, timeout=aiohttp.ClientTimeout(total=14)) as resp:
            if resp.status == 200:
                return await resp.json(content_type=None)
    except Exception as e:
        logger.warning(f"fetch_json {url}: {e}")
    return None


async def fetch_text(session: aiohttp.ClientSession, url: str) -> str:
    try:
        async with session.get(url, headers=UA, timeout=aiohttp.ClientTimeout(total=14)) as resp:
            if resp.status == 200:
                return await resp.text()
    except Exception as e:
        logger.warning(f"fetch_text {url}: {e}")
    return ""


def strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<script.*?>.*?</script>", " ", raw)
    raw = re.sub(r"(?is)<style.*?>.*?</style>", " ", raw)
    raw = re.sub(r"(?is)<[^>]+>", " ", raw)
    raw = html_lib.unescape(raw)
    return re.sub(r"\s+", " ", raw).strip()


async def web_search_snippets(query: str, max_snips: int = 6) -> str:
    lines = [f"Веб: {query}"]
    async with aiohttp.ClientSession() as session:
        ddg = await fetch_json(
            session,
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
        )
        if isinstance(ddg, dict):
            if ddg.get("AbstractText"):
                lines.append(f"DDG: {ddg['AbstractText'][:400]}")
            for t in (ddg.get("RelatedTopics") or [])[:4]:
                if isinstance(t, dict) and t.get("Text"):
                    lines.append(f"- {t['Text'][:220]}")
        html = await fetch_text(session, f"https://html.duckduckgo.com/html/?q={quote_plus(query)}")
        if html:
            titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', html, flags=re.I | re.S)
            for t in [strip_html(x) for x in titles][:max_snips]:
                if t:
                    lines.append(f"• {t[:180]}")
    if len(lines) == 1:
        lines.append("Поиск почти пустой. Не выдумывай.")
    return "\n".join(lines)[:2500]


async def liquipedia_search(game: str, query: str) -> str:
    base = {
        "counterstrike": "https://liquipedia.net/counterstrike/api.php",
        "dota2": "https://liquipedia.net/dota2/api.php",
    }.get(game, "https://liquipedia.net/dota2/api.php")
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(
            session,
            base,
            params={"action": "opensearch", "search": query, "limit": 5, "format": "json"},
        )
    if not data or not isinstance(data, list) or len(data) < 2:
        return f"Liquipedia ({game}): пусто по «{query}»"
    titles = data[1]
    descs = data[2] if len(data) > 2 else []
    links = data[3] if len(data) > 3 else []
    lines = [f"Liquipedia {game}:"]
    for i, title in enumerate(titles[:5]):
        d = descs[i] if i < len(descs) else ""
        link = links[i] if i < len(links) else ""
        lines.append(f"- {title}: {d} {link}".strip())
    return "\n".join(lines)


async def get_patch_context() -> str:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/constants/patch")
    if not data or len(data) < 2:
        return "Патч: данных OpenDota нет."
    cur = data[-1]
    prev = data[-2]
    return (
        f"Текущий патч Доты: {cur.get('name')} (с {cur.get('date')}). "
        f"Предыдущий: {prev.get('name')} (с {prev.get('date')}). "
        f"Если мало игр на новом патче — скажи, что выборка тонкая."
    )


async def load_heroes():
    global _heroes_cache, _heroes_by_name
    if _heroes_cache:
        return
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/heroes")
        if data:
            for h in data:
                _heroes_cache[h["id"]] = h["localized_name"]
                _heroes_by_name[h["localized_name"].lower()] = h["id"]
                short = h["name"].replace("npc_dota_hero_", "").replace("_", " ")
                _heroes_by_name[short] = h["id"]


async def load_pro_teams(force: bool = False):
    global _teams_cache, _teams_loaded_at
    if _teams_cache and not force and (time.time() - _teams_loaded_at) < 1800:
        return
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/teams")
        if data:
            _teams_cache = {}
            for t in data[:450]:
                name = (t.get("name") or "").lower()
                tag = (t.get("tag") or "").lower()
                if name:
                    _teams_cache[name] = t
                if tag and tag != name:
                    _teams_cache[tag] = t
            _teams_loaded_at = time.time()


async def find_team(query: str) -> Optional[dict]:
    await load_pro_teams()
    q = query.lower().strip()
    if q in _teams_cache:
        return _teams_cache[q]
    for name, t in _teams_cache.items():
        if q in name or name in q:
            return t
    return None


async def get_team_form(team_id: int) -> str:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/teams/{team_id}/matches")
    matches = (data or [])[:10]
    if not matches:
        return "свежих матчей не вижу"
    wins = 0
    lines = []
    for m in matches:
        radiant = m.get("radiant")
        radiant_win = m.get("radiant_win")
        won = (radiant and radiant_win) or (not radiant and not radiant_win)
        if won:
            wins += 1
        opp = m.get("opposing_team_name") or "?"
        dur = (m.get("duration") or 0) // 60
        lines.append(f"{'W' if won else 'L'} vs {opp} ({dur}м)")
    return f"форма {wins}/{len(matches)} последних: " + "; ".join(lines[:8])


async def get_team_roster_notes(team: dict) -> str:
    tid = team.get("team_id")
    name = team.get("name") or "?"
    if not tid:
        return f"{name}: нет team_id"
    async with aiohttp.ClientSession() as session:
        players = await fetch_json(session, f"{OPENDOTA}/teams/{tid}/players") or []
    current = [p for p in players if p.get("is_current_team_member")]
    if not current:
        return f"{name}: текущий состав OpenDota не отдал — не выдумывай"
    names = [
        str(p.get("name") or p.get("personaname"))
        for p in current[:7]
        if p.get("name") or p.get("personaname")
    ]
    return f"ТЕКУЩИЙ состав {name}: {', '.join(names)}"


async def get_match_info(match_id: int):
    async with aiohttp.ClientSession() as session:
        return await fetch_json(session, f"{OPENDOTA}/matches/{match_id}")


async def get_live_games() -> list:
    async with aiohttp.ClientSession() as session:
        return (await fetch_json(session, f"{OPENDOTA}/live")) or []


async def get_upcoming_dota_context() -> str:
    lines = ["=== ДОТА СЕЙЧАС ==="]
    lives = await get_live_games()
    pro = [g for g in lives if g.get("team_name_radiant") or g.get("team_name_dire")]
    if pro:
        lines.append("Лайв:")
        for g in pro[:8]:
            lines.append(
                f"• {g.get('team_name_radiant') or 'R'} vs {g.get('team_name_dire') or 'D'} | "
                f"{g.get('radiant_score', 0)}:{g.get('dire_score', 0)}"
            )
    else:
        lines.append("Лайв про не вижу.")
    async with aiohttp.ClientSession() as session:
        prom = await fetch_json(session, f"{OPENDOTA}/proMatches") or []
    if prom:
        lines.append("Свежие завершённые:")
        for m in prom[:10]:
            lines.append(
                f"• {m.get('radiant_name') or '?'} vs {m.get('dire_name') or '?'} | "
                f"{m.get('league_name') or '?'} | {'R' if m.get('radiant_win') else 'D'} win"
            )
    lines.append(await get_patch_context())
    lines.append("Календаря на завтра полностью нет. BO5 не угадывай.")
    return "\n".join(lines)


async def internet_bundle(user_text: str, teams: List[str], sport_hint: str) -> str:
    chunks = []
    searches = [user_text[:120]]
    if sport_hint == "cs":
        searches += [f"HLTV {user_text[:80]}", f"CS2 {user_text[:60]} roster form"]
    elif sport_hint == "dota":
        searches += [f"Dota 2 {user_text[:80]}", f"{user_text[:60]} roster"]
    elif sport_hint == "football":
        searches += [f"{user_text[:80]} lineup injuries form"]
    tasks = [web_search_snippets(q) for q in searches[:3]]
    if sport_hint in ("cs", "dota") and teams:
        game = "counterstrike" if sport_hint == "cs" else "dota2"
        for t in teams[:2]:
            tasks.append(liquipedia_search(game, t))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, str) and r.strip():
            chunks.append(r)
    chunks.append(
        "Нет состава/BO/кэфа в тексте выше — не выдумывай. "
        "БК: BetBoom/Pari/Winline/Fonbet."
    )
    return "\n\n".join(chunks)[:6000]


async def build_draft_context(hero_names: List[str]) -> str:
    if not hero_names:
        return ""
    await load_heroes()
    return "Герои в драфте:\n" + "\n".join(f"- {n}" for n in hero_names[:10])

def find_heroes_in_text(text: str) -> List[str]:
    if not _heroes_by_name:
        return []
    tl = text.lower()
    found = []
    for name in sorted(_heroes_by_name.keys(), key=len, reverse=True):
        if len(name) >= 3 and name in tl and name not in [f.lower() for f in found]:
            found.append(_heroes_cache.get(_heroes_by_name[name], name))
    return found[:10]


def extract_team_names(text: str) -> List[str]:
    names = []
    lower = text.lower()
    for alias, canonical in TEAM_ALIASES.items():
        if re.search(rf"(?<![a-zа-я0-9]){re.escape(alias)}(?![a-zа-я0-9])", lower):
            if canonical not in [n.lower() for n in names]:
                names.append(canonical)
    for m in re.finditer(
        r"([A-Za-zА-Яа-я0-9\s\.]{2,25})\s+(?:vs|VS|против|—|-|–)\s+([A-Za-zА-Яа-я0-9\s\.]{2,25})",
        text,
    ):
        for g in m.groups():
            c = TEAM_ALIASES.get(g.strip(" .,-").lower(), g.strip(" .,-").lower())
            if len(c) > 1 and c not in [n.lower() for n in names]:
                names.append(c)
    return names[:4]


def detect_sport(lower: str) -> str:
    if any(w in lower for w in ["кс", "cs2", "cs 2", "hltv", "контра"]):
        return "cs"
    if any(w in lower for w in ["дота", "dota"]):
        return "dota"
    if any(w in lower for w in ["футбол", "soccer", "апл", "рпл"]):
        return "football"
    return "mixed"


def rough_win_probability(advantage: float = 0.0, minute: int = 0) -> dict:
    base = 50 + advantage * 0.9
    tf = min(minute / 40.0, 1.0)
    adj = max(8, min(92, 50 + (base - 50) * (0.55 + 0.45 * tf)))
    return {
        "10": max(12, min(88, adj - 4)),
        "20": max(12, min(88, adj)),
        "30": max(12, min(88, adj + 3)),
        "late": max(12, min(88, adj + 5)),
    }


def make_probability_graph(probs: dict, title: str = "Шансы") -> bytes:
    labels = ["10'", "20'", "30'", "лейт"]
    keys = ["10", "20", "30", "late"]
    values = [float(probs.get(k, 50)) for k in keys]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#0b0f1a")
    ax.set_facecolor("#121826")
    x = list(range(len(labels)))
    ax.fill_between(x, values, 50, where=[v >= 50 for v in values], color="#2ecc71", alpha=0.15)
    ax.fill_between(x, values, 50, where=[v < 50 for v in values], color="#e74c3c", alpha=0.15)
    ax.axhline(50, color="#3d4a63", linewidth=1, linestyle="--")
    ax.plot(
        x, values, color="#f0b429", linewidth=3.2, marker="o", markersize=10,
        markerfacecolor="#0b0f1a", markeredgewidth=2.5, markeredgecolor="#f0b429",
    )
    for i, v in enumerate(values):
        color = "#2ecc71" if v >= 50 else "#e74c3c"
        ax.annotate(
            f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(0, 14),
            ha="center", color=color, fontsize=12, fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#d7e0f2", fontsize=11)
    ax.set_ylabel("Шанс %", color="#9aa6bf")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.3, len(labels) - 0.7)
    ax.set_title(title, color="#f5f7fb", fontsize=14, fontweight="bold", pad=14)
    ax.tick_params(colors="#9aa6bf")
    for spine in ax.spines.values():
        spine.set_color("#243047")
    ax.grid(True, axis="y", alpha=0.18, color="#ffffff")
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


async def text_to_voice(text: str) -> Optional[bytes]:
    clean = re.sub(r"[*_`#>•]+", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()[:700]
    if not clean:
        return None
    try:
        import edge_tts
        for voice in ["ru-RU-SvetlanaNeural", "ru-RU-DariyaNeural"]:
            tmp = None
            try:
                communicate = edge_tts.Communicate(clean, voice=voice, rate="+6%")
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    tmp = f.name
                await communicate.save(tmp)
                with open(tmp, "rb") as f:
                    data = f.read()
                if data and len(data) > 800:
                    return data
            except Exception as e:
                logger.error(f"edge-tts {voice}: {e}")
            finally:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except Exception:
                        pass
    except Exception as e:
        logger.error(f"edge-tts: {e}")
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=clean, lang="ru").write_to_fp(buf)
        data = buf.getvalue()
        if data and len(data) > 800:
            return data
    except Exception as e:
        logger.error(f"gTTS: {e}")
    return None


async def ask_kate(user_text: str, extra_context: str = "", history: list | None = None, notes: list | None = None) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if LEARNED_FACTS:
        messages.append({"role": "system", "content": "Правки пользователя:\n- " + "\n- ".join(LEARNED_FACTS[-15:])})
    if notes:
        messages.append({"role": "system", "content": "Заметки:\n- " + "\n- ".join(notes[-8:])})
    if extra_context:
        messages.append({"role": "system", "content": f"Свежий контекст:\n{extra_context}"})
    if history:
        for role, content in history[-12:]:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})

    last_err = "?"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for model in [MODEL, FALLBACK_MODEL]:
        payload = {"model": model, "messages": messages, "temperature": 0.78, "max_tokens": 1100}
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=70),
                ) as resp:
                    data = await resp.json()
                    if resp.status != 200:
                        last_err = str(data)[:200]
                        continue
                    text = data["choices"][0]["message"]["content"]
                    if text:
                        return text.strip()
        except Exception as e:
            last_err = str(e)
            logger.error(f"Groq {model}: {e}")
    return f"Бля, мозги подвисли. {last_err[:160]}"


def guess_gender(user) -> str:
    if not user or not user.first_name:
        return "unknown"
    name = "".join(ch for ch in user.first_name.strip().lower().split()[0] if ch.isalpha() or ch in "-'")
    if name in MALE_NAMES:
        return "male"
    if name in FEMALE_NAMES:
        return "female"
    if name.endswith(("а", "я", "ия", "ья")) and name not in {"никита", "илья", "саша", "женя"}:
        return "female"
    return "unknown"


@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Йо, я Кэйт.\n"
        "Форма по последним матчам, текущие составы, патч, лайв OpenDota + веб.\n"
        "Коротко, по делу, с подколом.\n"
        "«голосом» — озвучу. БК: BetBoom / Pari / Winline / Fonbet."
    )


@dp.message(F.text)
async def handle_text(message: Message):
    text = message.text.strip()
    lower = text.lower()
    want_voice = any(w in lower for w in ["голосом", "скажи голосом", "озвучь", "voice"])
    simple = ["привет", "здарова", "здравствуй", "как дела", "чё как", "ку", "хай", "йо"]
    chat_id = message.chat.id
    history = list(CHAT_MEMORY[chat_id])
    notes = USER_NOTES[chat_id]
    gender = guess_gender(message.from_user)
    gender_hint = {
        "male": "Собеседник скорее парень.",
        "female": "Собеседница скорее девушка.",
        "unknown": "Пол неясен.",
    }[gender]

    if any(w in lower for w in ["запомни", "на самом деле", "неправильн", "это bo5", "это bo3", "это bo1", "состав сейчас"]):
        LEARNED_FACTS.append(text[:240])
        del LEARNED_FACTS[:-40]
        USER_NOTES[chat_id].append(text[:200])
        USER_NOTES[chat_id] = USER_NOTES[chat_id][-20:]

    if lower in simple or lower.rstrip("!?.") in simple:
        reply = await ask_kate(text, extra_context=gender_hint, history=history, notes=notes)
        CHAT_MEMORY[chat_id].append(("user", text))
        CHAT_MEMORY[chat_id].append(("assistant", reply))
        await message.answer(reply)
        if want_voice:
            vd = await text_to_voice(reply)
            if vd:
                await message.answer_voice(BufferedInputFile(vd, filename="kate.mp3"))
            else:
                await message.answer("Голос не записался.")
        return

    await message.answer("Сек, смотрю форму, составы и патч…")

    await load_heroes()
    await load_pro_teams(force=True)
    sport = detect_sport(lower)
    team_names = extract_team_names(text)
    extra_parts = [
        gender_hint,
        "Учитывай последние матчи как состояние команды. Состав — только текущий. "
        "BO5 только если известно. Используй патч из контекста.",
    ]
    graph_bytes = None

    try:
        net = await internet_bundle(text, team_names, sport)
        if net:
            extra_parts.append(net)
    except Exception as e:
        logger.error(f"internet: {e}")

    if sport == "dota" or any(w in lower for w in ["дота", "dota", "ближайш", "сегодня", "завтра", "матчи", "лайв", "патч"]):
        extra_parts.append(await get_upcoming_dota_context())
    else:
        try:
            extra_parts.append(await get_patch_context())
        except Exception:
            pass

    match_id = None
    m = re.search(r"(?:matchid|match|матч)[^\d]*(\d{8,12})", lower)
    if m:
        match_id = int(m.group(1))
    if match_id:
        md = await get_match_info(match_id)
        if md:
            radiant, dire = [], []
            for p in md.get("players", []):
                name = _heroes_cache.get(p.get("hero_id"), "?")
                (radiant if p.get("isRadiant") else dire).append(name)
            extra_parts.append(
                f"Матч {match_id}\nRadiant: {', '.join(radiant)}\nDire: {', '.join(dire)}"
            )
            dc = await build_draft_context(radiant + dire)
            if dc:
                extra_parts.append(dc)

    teams_found = []
    for tn in team_names:
        t = await find_team(tn)
        if t and t not in teams_found:
            teams_found.append(t)
    if teams_found:
        for t in teams_found[:2]:
            tid = t.get("team_id")
            name = t.get("name") or "?"
            if tid:
                form = await get_team_form(tid)
                roster = await get_team_roster_notes(t)
                extra_parts.append(f"{name}\n{form}\n{roster}\nРейтинг: {t.get('rating') or '—'}")
        if len(teams_found) >= 2:
            r1 = teams_found[0].get("rating") or 1000
            r2 = teams_found[1].get("rating") or 1000
            adv = max(-18, min(18, (r1 - r2) / 40.0))
            probs = rough_win_probability(adv, 0)
            n1 = teams_found[0].get("name") or "T1"
            n2 = teams_found[1].get("name") or "T2"
            graph_bytes = make_probability_graph(probs, title=f"{n1} vs {n2}")
            extra_parts.append(
                f"Предварительные %: 10={probs['10']:.0f} 20={probs['20']:.0f} "
                f"30={probs['30']:.0f} лейт={probs['late']:.0f}. Без драфта — только форма."
            )

    mentioned = find_heroes_in_text(text)
    if mentioned and not match_id:
        extra_parts.append(await build_draft_context(mentioned))
        extra_parts.append(f"Драфт: {', '.join(mentioned)}")

    reply = await ask_kate(text, extra_context="\n\n".join(extra_parts), history=history, notes=notes)
    CHAT_MEMORY[chat_id].append(("user", text))
    CHAT_MEMORY[chat_id].append(("assistant", reply))
    await message.answer(reply)

    if graph_bytes:
        await message.answer_photo(
            BufferedInputFile(graph_bytes, filename="probs.png"),
            caption="По форме/рейтингу, не догма.",
        )

    if want_voice:
        vd = await text_to_voice(reply)
        if vd:
            await message.answer_voice(BufferedInputFile(vd, filename="kate.mp3"))
        else:
            await message.answer("Голос не записался.")


@dp.message(F.voice)
async def handle_voice(message: Message):
    await message.answer("Услышала. Для озвучки ответа — «голосом».")


async def main():
    logger.info("Кэйт старт")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
