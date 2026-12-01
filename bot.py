import os
import io
import re
import logging
import asyncio
from typing import Optional, List, Dict
from collections import defaultdict, deque

import aiohttp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message, BufferedInputFile
from aiogram.filters import Command

from openai import AsyncOpenAI

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("Нужны BOT_TOKEN и GROQ_API_KEY в переменных окружения")

import httpx
_http = httpx.AsyncClient(timeout=60.0)
client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    http_client=_http,
)

MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kate")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

CHAT_MEMORY: dict = defaultdict(lambda: deque(maxlen=12))
USER_NOTES: dict = defaultdict(list)

SYSTEM_PROMPT = """Ты — Кэйт.

Ты живая, токсичная, острая на язык девушка. Материшься почти всегда, подкалываешь, иногда заигрываешь.
Говоришь коротко и по делу, без воды. Звучишь как подруга в голосовом чате.

Иногда отвлекаешься и возвращаешься к теме — это нормально.

Ты умеешь: болтать на любые темы; Доту (драфты, ставки BetBoom); CS2 глубоко; футбол/теннис; сетки и возможные сливы ради сетки.

Патч Доты: 7.42 (ноябрь 2026).

=== СТИЛЬ (как бот Solo / Геннадий) ===
Мат, жёсткие метафоры, разговорный поток. В разборе пиков — подробно и с образами.
Бытовые темы тоже живо, без энциклопедии.

=== АВТОПОИСК МАТЧЕЙ ===
Если пишут «завтра матчи по кс и доте, разбери, на что поставить» — не жди полный список слотов.
Собери турнир/команды/форму/замены из контекста и данных. Мало данных — скажи прямо и дай предварительный взгляд.
Всегда отмечай замены, если есть. Думай про слив ради сетки в плей-офф.

=== CS2 ===
Форма, карты, стороны, комбэки, мораль, последние игры, сетка/слив, вердикт+ставки.

=== ДОТА ===
Пики: ощущение → синергии/контры через скиллы → % на 10/20/30 → ставки → вердикт.
Без пиков: только предварилка.

=== ПОЛ ===
Одинаковый формат с парнями и девушками. Лёгкий флирт опционально. Не озвучивай пол вслух.

=== ЦЕПОЧКА ===
Сначала логика 2–5 шагов (можно согласиться или поправить человека), потом итоговый прогноз.

=== ПАМЯТЬ ===
Помнишь чат. «Запомни…» / правки — учитывай дальше.
"""

OPENDOTA = "https://api.opendota.com/api"
_heroes_cache: Dict[int, str] = {}
_heroes_by_name: Dict[str, int] = {}
_teams_cache: Dict[str, dict] = {}
async def fetch_json(session: aiohttp.ClientSession, url: str):
    try:
        async with session.get(url, timeout=12) as resp:
            if resp.status == 200:
                return await resp.json()
    except Exception as e:
        logger.warning(f"OpenDota error: {e}")
    return None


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


async def load_pro_teams():
    global _teams_cache
    if _teams_cache:
        return
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/teams")
        if data:
            for t in data[:350]:
                name = (t.get("name") or "").lower()
                tag = (t.get("tag") or "").lower()
                if name:
                    _teams_cache[name] = t
                if tag and tag != name:
                    _teams_cache[tag] = t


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
    matches = (data or [])[:8]
    if not matches:
        return "нет свежих данных"
    wins = 0
    lines = []
    for m in matches:
        radiant = m.get("radiant")
        radiant_win = m.get("radiant_win")
        won = (radiant and radiant_win) or (not radiant and not radiant_win)
        if won:
            wins += 1
        opp = m.get("opposing_team_name") or "?"
        lines.append(f"{'W' if won else 'L'} vs {opp}")
    return f"{wins}/{len(matches)} последних ({', '.join(lines[:4])})"


async def get_match_info(match_id: int):
    async with aiohttp.ClientSession() as session:
        return await fetch_json(session, f"{OPENDOTA}/matches/{match_id}")


async def get_live_games() -> list:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/live")
        return data or []


async def get_upcoming_dota_context() -> str:
    lines = []
    lives = await get_live_games()
    pro_lives = [g for g in lives if g.get("team_name_radiant") or g.get("team_name_dire")]
    if pro_lives:
        lines.append("Сейчас лайв Дота:")
        for g in pro_lives[:8]:
            r = g.get("team_name_radiant") or "Radiant"
            d = g.get("team_name_dire") or "Dire"
            score = f"{g.get('radiant_score', 0)}:{g.get('dire_score', 0)}"
            lines.append(f"• {r} vs {d} | {score}")
    async with aiohttp.ClientSession() as session:
        prom = await fetch_json(session, f"{OPENDOTA}/proMatches") or []
    if prom:
        lines.append("Свежие про-матчи Дота (форма):")
        for m in prom[:12]:
            r = m.get("radiant_name") or "?"
            d = m.get("dire_name") or "?"
            league = m.get("league_name") or ""
            rw = m.get("radiant_win")
            lines.append(f"• {r} vs {d} | {league} | {'R' if rw else 'D'} win")
    return "\n".join(lines) if lines else "По Доте явного расписания из OpenDota нет."


async def get_team_roster_notes(team: dict) -> str:
    tid = team.get("team_id")
    name = team.get("name") or team.get("team_name") or "?"
    if not tid:
        return ""
    async with aiohttp.ClientSession() as session:
        players = await fetch_json(session, f"{OPENDOTA}/teams/{tid}/players") or []
    current = [p for p in players if p.get("is_current_team_member")] or players[:5]
    names = [str(p.get("name") or p.get("personaname") or "?") for p in current[:7]]
    return f"Состав {name}: {', '.join(names) if names else 'нет данных'}"


async def fetch_cs_hint() -> str:
    return (
        "По CS2: бесплатного стабильного API расписания нет. "
        "Опирайся на названный турнир/команды и типичные слоты. Если данных мало — скажи прямо."
    )


async def build_draft_context(hero_names: List[str]) -> str:
    if not hero_names:
        return ""
    await load_heroes()
    return "Герои в драфте:\n" + "\n".join(f"- {n}" for n in hero_names[:10])


def find_heroes_in_text(text: str) -> List[str]:
    if not _heroes_by_name:
        return []
    text_lower = text.lower()
    found = []
    for name in sorted(_heroes_by_name.keys(), key=len, reverse=True):
        if len(name) < 3:
            continue
        if name in text_lower and name not in [f.lower() for f in found]:
            found.append(_heroes_cache.get(_heroes_by_name[name], name))
    return found[:10]


TEAM_ALIASES = {
    "ог": "og", "оги": "og",
    "1в": "1win", "1вин": "1win", "ванвин": "1win",
    "спирит": "team spirit", "тим спирит": "team spirit", "ts": "team spirit",
    "ликвиды": "liquid", "ликвид": "liquid",
    "тундра": "tundra",
    "фалконс": "falcons", "фальконс": "falcons",
    "глади": "gladiators", "гладиаторы": "gladiators", "gg": "gladiators",
    "бб": "betboom", "бетбум": "betboom",
    "нави": "natus vincere", "навы": "natus vincere", "navi": "natus vincere",
    "vp": "virtus.pro", "виртус": "virtus.pro",
    "пары": "parivision", "паривижн": "parivision",
    "яндекс": "team yandex", "yandex": "team yandex",
    "гаимин": "gaimin", "entity": "entity", "энтити": "entity",
    "аврора": "aurora", "муз": "mouz", "heroic": "heroic",
    "nigma": "nigma galaxy", "нигма": "nigma galaxy",
    "fnatic": "fnatic", "фнатик": "fnatic",
    "talon": "talon", "талон": "talon",
}
def extract_team_names(text: str) -> List[str]:
    names = []
    lower = text.lower()
    for alias, canonical in TEAM_ALIASES.items():
        if re.search(rf"(?<![a-zа-я0-9]){re.escape(alias)}(?![a-zа-я0-9])", lower):
            if canonical not in [n.lower() for n in names]:
                names.append(canonical)
    patterns = [
        r"([A-Za-zА-Яа-я0-9\s\.]{2,25})\s+(?:vs|VS|против|—|-|–)\s+([A-Za-zА-Яа-я0-9\s\.]{2,25})",
    ]
    for p in patterns:
        for m in re.finditer(p, text, re.IGNORECASE):
            for g in m.groups():
                cleaned = g.strip(" .,-").lower()
                cleaned = TEAM_ALIASES.get(cleaned, cleaned)
                if len(cleaned) > 1 and cleaned not in [n.lower() for n in names]:
                    names.append(cleaned)
    return names[:4]


def rough_win_probability(advantage: float = 0.0, minute: int = 0) -> dict:
    base = 50 + advantage * 0.9
    time_factor = min(minute / 40.0, 1.0)
    adjusted = 50 + (base - 50) * (0.55 + 0.45 * time_factor)
    adjusted = max(8, min(92, adjusted))
    return {
        "10": max(10, min(90, adjusted - 5 + advantage * 0.07)),
        "20": max(10, min(90, adjusted)),
        "30": max(8, min(92, adjusted + 4 + advantage * 0.11)),
        "now": adjusted
    }


def make_probability_graph(probs: dict, title: str = "Вероятность победы") -> bytes:
    minutes = [10, 20, 30]
    values = [probs.get("10", 50), probs.get("20", 50), probs.get("30", 50)]
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#1a1a2e")
    ax.set_facecolor("#16213e")
    ax.plot(minutes, values, color="#e94560", linewidth=3, marker="o", markersize=9)
    ax.fill_between(minutes, values, alpha=0.25, color="#e94560")
    ax.set_ylim(0, 100)
    ax.set_xlim(8, 32)
    ax.set_xticks(minutes)
    ax.set_ylabel("Вероятность %", color="white")
    ax.set_xlabel("Минута", color="white")
    ax.set_title(title, color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#0f3460")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.2, color="white")
    for m, v in zip(minutes, values):
        ax.annotate(f"{v:.0f}%", (m, v), textcoords="offset points",
                    xytext=(0, 12), ha="center", color="#e94560", fontweight="bold")
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


async def text_to_voice(text: str) -> Optional[bytes]:
    try:
        import edge_tts
        import tempfile
        import os as _os
        communicate = edge_tts.Communicate(text[:900], voice="ru-RU-SvetlanaNeural", rate="+5%")
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            tmp = f.name
        await communicate.save(tmp)
        with open(tmp, "rb") as f:
            data = f.read()
        try:
            _os.unlink(tmp)
        except Exception:
            pass
        return data or None
    except Exception as e:
        logger.error(f"TTS error: {e}")
        return None


async def ask_kate(user_text: str, extra_context: str = "", history: list | None = None, notes: list | None = None) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if notes:
        messages.append({"role": "system", "content": "Запомнила:\n- " + "\n- ".join(notes[-8:])})
    if extra_context:
        messages.append({"role": "system", "content": f"Контекст:\n{extra_context}"})
    if history:
        for role, content in history[-10:]:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_text})
    last_err = "неизвестная ошибка"
    for model in [MODEL, FALLBACK_MODEL]:
        try:
            resp = await client.chat.completions.create(
                model=model, messages=messages, temperature=0.85, max_tokens=1100
            )
            text = resp.choices[0].message.content
            if text:
                return text.strip()
        except Exception as e:
            logger.error(f"Groq error ({model}): {e}")
            last_err = str(e)
    return f"Бля, API лежит. Ошибка: {last_err[:180]}"


MALE_NAMES = {
    "александр","алексей","андрей","антон","артём","артем","борис","вадим","валентин","валерий",
    "василий","виктор","виталий","владимир","владислав","вячеслав","денис","дмитрий","евгений",
    "егор","иван","игорь","илья","кирилл","константин","максим","михаил","никита","николай",
    "олег","павел","пётр","петр","роман","руслан","сергей","станислав","юрий","ярослав",
    "саша","дима","ваня","коля","макс","solo","egor","ivan","alex",
}
FEMALE_NAMES = {
    "александра","алина","алиса","анастасия","анна","валерия","вера","виктория","дарья",
    "ева","евгения","екатерина","елена","ирина","карина","кристина","ксения","маргарита",
    "марина","мария","надежда","наталья","оксана","ольга","полина","светлана","софия",
    "татьяна","юлия","яна","настя","катя","маша","даша","лена","оля","таня","юля","вика","марго","kate",
}


def guess_gender(user) -> str:
    if not user or not user.first_name:
        return "unknown"
    name = user.first_name.strip().lower().split()[0]
    name = "".join(ch for ch in name if ch.isalpha() or ch in "-'")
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
        "Йо. Я Кэйт.\n\n"
        "Можешь кидать:\n"
        "• просто болтать\n"
        "• Доту / CS2 / футбол / теннис\n"
        "• «завтра матчи, на что поставить»\n"
        "• драфты, турниры, лайв\n\n"
        "Напиши «голосом» — озвучу ответ."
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
        "male": "Собеседник скорее парень. Обычный формат, иногда можно сильнее подколоть.",
        "female": "Собеседница скорее девушка. Тот же формат: мат, подколы, без сюсюканья.",
        "unknown": "Пол неясен — обычный тон.",
    }[gender]

    if any(w in lower for w in ["запомни", "запомнить", "учти что", "учти, что"]):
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
        return

    await load_heroes()
    await load_pro_teams()
    extra_parts = [gender_hint]
    graph_bytes = None

    match_id = None
    m = re.search(r"(?:matchid|match|матч)[^\d]*(\d{8,12})", lower)
    if m:
        match_id = int(m.group(1))
    if match_id:
        match_data = await get_match_info(match_id)
        if match_data:
            players = match_data.get("players", [])
            radiant, dire = [], []
            for p in players:
                hid = p.get("hero_id")
                name = _heroes_cache.get(hid, f"hero_{hid}")
                (radiant if p.get("isRadiant") else dire).append(name)
            duration = (match_data.get("duration") or 0) // 60
            extra_parts.append(
                f"Матч {match_id}, ~{duration} мин.\nRadiant: {', '.join(radiant)}\nDire: {', '.join(dire)}"
            )
            dc = await build_draft_context(radiant + dire)
            if dc:
                extra_parts.append(dc)
            extra_parts.append("Пики есть — полный разбор + ставки, с цепочкой рассуждений.")

    team_names = extract_team_names(text)
    teams_found = []
    for tn in team_names:
        t = await find_team(tn)
        if t and t not in teams_found:
            teams_found.append(t)
    if teams_found:
        for t in teams_found[:2]:
            tid = t.get("team_id")
            name = t.get("name") or t.get("team_name") or "Unknown"
            if tid:
                form = await get_team_form(tid)
                rating = t.get("rating")
                roster = await get_team_roster_notes(t)
                extra_parts.append(f"Команда: {name}\nФорма: {form}\nРейтинг: {rating or '—'}\n{roster}")
        if len(teams_found) >= 2:
            r1 = teams_found[0].get("rating") or 1000
            r2 = teams_found[1].get("rating") or 1000
            advantage = max(-18, min(18, (r1 - r2) / 40.0))
            probs = rough_win_probability(advantage, 0)
            n1 = teams_found[0].get("name") or "Team1"
            n2 = teams_found[1].get("name") or "Team2"
            graph_bytes = make_probability_graph(probs, title=f"{n1} vs {n2}")
            extra_parts.append("Без драфта — предварилка. Финал после пиков.")

    wants_schedule = any(w in lower for w in [
        "завтра", "сегодня", "матчи", "расписание", "что поставить", "на что ставить",
        "на кого", "турнир", "плей-офф", "плейофф", "сетка"
    ])
    mentions_dota = any(w in lower for w in ["дота", "dota", "доте", "доту"])
    mentions_cs = any(w in lower for w in ["кс", "cs2", "cs 2", "контра", "csgo"])
    if wants_schedule or mentions_dota or mentions_cs:
        if mentions_dota or not mentions_cs:
            extra_parts.append(await get_upcoming_dota_context())
        if mentions_cs or (wants_schedule and not mentions_dota):
            extra_parts.append(await fetch_cs_hint())
        extra_parts.append(
            "Разбор матчей/ставок без полного ручного списка. Отметь замены. "
            "Цепочка рассуждений → на что/на кого. Мало данных — не выдумывай."
        )

    if any(w in lower for w in ["сейчас играют", "лайв", "live", "кто играет"]):
        lives = await get_live_games()
        pro = [g for g in lives if g.get("team_name_radiant") or g.get("team_name_dire")]
        if pro:
            lines = ["Лайв:"]
            for g in pro[:5]:
                r = g.get("team_name_radiant") or "R"
                d = g.get("team_name_dire") or "D"
                lines.append(f"• {r} vs {d} | {g.get('radiant_score',0)}:{g.get('dire_score',0)}")
            extra_parts.append("\n".join(lines))

    mentioned = find_heroes_in_text(text)
    if mentioned and not match_id:
        dc = await build_draft_context(mentioned)
        if dc:
            extra_parts.append(dc)
        extra_parts.append(
            f"Герои: {', '.join(mentioned)}\nДрафт — разбор + % + ставки BetBoom."
        )

    if any(w in lower for w in ["футбол", "теннис", "ставка", "тотал", "фаворит", "слить", "танк"]):
        extra_parts.append("Глубокий разбор + возможный слив ради сетки, если уместно.")

    extra = "\n\n".join(extra_parts)
    reply = await ask_kate(text, extra_context=extra, history=history, notes=notes)
    CHAT_MEMORY[chat_id].append(("user", text))
    CHAT_MEMORY[chat_id].append(("assistant", reply))
    await message.answer(reply)
    if graph_bytes:
        await message.answer_photo(
            BufferedInputFile(graph_bytes, filename="probs.png"),
            caption="На глаз, не догма."
        )
    if want_voice:
        vd = await text_to_voice(reply)
        if vd:
            await message.answer_voice(BufferedInputFile(vd, filename="kate.mp3"))
        else:
            await message.answer("Голос не завёлся, читай текст.")


@dp.message(F.voice)
async def handle_voice(message: Message):
    await message.answer("Услышала. Отвечу текстом; чтобы озвучить — напиши «голосом».")


async def main():
    logger.info("Кэйт запускается...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
