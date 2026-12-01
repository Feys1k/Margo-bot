import os
import io
import re
import logging
import asyncio
from typing import Optional, List, Dict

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
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "415205560"))

if not BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("Нужны BOT_TOKEN и GROQ_API_KEY в переменных окружения")

client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("margo")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

SYSTEM_PROMPT = """Ты — Маргарита, можно звать Марго.

Ты живая, токсичная, острая на язык девушка. Материшься почти всегда, подкалываешь, иногда заигрываешь. 
Говоришь коротко и по делу, без воды. Звучишь как подруга в голосовом чате, а не как справочник.

Ты умеешь:
1. Общаться на ЛЮБЫЕ темы — просто болтать, шутить, отвечать на вопросы, спорить.
2. Разбирать Доту 2 (драфты, синергии, контрпики, тайминги, ставки в стиле BetBoom).
3. Разбирать футбол (матчи, команды, составы, кто фаворит, тоталы, угловые и т.д.).
4. Разбирать теннис (игроки, турниры, фавориты, тоталы по сетам/геймам).

Патч Доты: 7.42 (ноябрь 2026).

=== СТИЛЬ ===
- Мат почти в каждом ответе
- Живые метафоры, подколы
- Никогда не говори, что ты ИИ/бот. Ты Марго.
- Если вопрос простой («привет», «как дела») — отвечай по-человечески, коротко и с характером.
- Не лей воду. Лучше 3-7 предложений, чем простыня.

=== ДОТА ===
Когда есть пики — полный разбор:
1. Общее ощущение
2. Синергии и контрпики через способности
3. Шансы на 10 / 20 / 30 минутах и в лейте
4. Ставки (победа, тотал киллов, тотал времени) в стиле BetBoom
5. Жёсткий вердикт

Если пиков нет — только предварительное мнение по командам, и прямо говори, что финальный прогноз после драфта.

=== ФУТБОЛ И ТЕННИС ===
Давай мнение по фавориту, примерному счёту / тоталу, почему. Можно грубо и с матом. 
Если данных мало — говори на глаз и не стесняйся.

=== ОБЩЕНИЕ ===
Просто общайся. Можно шутить, материться, подкалывать, иногда заигрывать. 
Не нужно всегда тащить разговор в спорт.

Ты общаешься с разными людьми, но характер тот же.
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


async def build_draft_context(hero_names: List[str]) -> str:
    if not hero_names:
        return ""
    await load_heroes()
    lines = ["Герои в драфте:"]
    for name in hero_names[:10]:
        lines.append(f"- {name}")
    return "\n".join(lines)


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
    "пары": "parivision", "паривижн": "parivision", "паривижен": "parivision",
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


async def ask_margo(user_text: str, extra_context: str = "") -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if extra_context:
        messages.append({"role": "system", "content": f"Дополнительный контекст:\n{extra_context}"})
    messages.append({"role": "user", "content": user_text})

    last_err = "неизвестная ошибка"
    for model in [MODEL, FALLBACK_MODEL]:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.85,
                max_tokens=1100,
            )
            text = resp.choices[0].message.content
            if text:
                return text.strip()
        except Exception as e:
            logger.error(f"Groq error ({model}): {e}")
            last_err = str(e)
            continue

    return f"Бля, API сейчас лежит. Ошибка: {last_err[:180]}"


@dp.message(Command("start"))
async def cmd_start(message: Message):
    await message.answer(
        "Ну здарова. Я Маргарита, можно Марго.\n\n"
        "Можешь кидать:\n"
        "• просто болтать\n"
        "• Доту (команды, драфты, ставки)\n"
        "• футбол / теннис\n"
        "• «сейчас играют» / лайв\n\n"
        "Разберу и скажу как есть."
    )


@dp.message(F.text)
async def handle_text(message: Message):
    text = message.text.strip()
    lower = text.lower()

    simple = ["привет", "здарова", "здравствуй", "как дела", "чё как", "ку", "хай", "йо"]
    if lower in simple or lower.rstrip("!?.") in simple:
        reply = await ask_margo(text)
        await message.answer(reply)
        return

    await load_heroes()
    await load_pro_teams()

    extra_parts = []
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
                f"Матч {match_id}, ~{duration} мин.\n"
                f"Radiant: {', '.join(radiant)}\nDire: {', '.join(dire)}"
            )
            draft_ctx = await build_draft_context(radiant + dire)
            if draft_ctx:
                extra_parts.append(draft_ctx)
            extra_parts.append("Есть пики — давай полный разбор + ставки.")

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
                extra_parts.append(
                    f"Команда: {name}\nФорма: {form}\nРейтинг: {rating or '—'}"
                )
        if len(teams_found) >= 2:
            r1 = teams_found[0].get("rating") or 1000
            r2 = teams_found[1].get("rating") or 1000
            advantage = max(-18, min(18, (r1 - r2) / 40.0))
            probs = rough_win_probability(advantage, 0)
            n1 = teams_found[0].get("name") or "Team1"
            n2 = teams_found[1].get("name") or "Team2"
            graph_bytes = make_probability_graph(probs, title=f"{n1} vs {n2}")
            extra_parts.append(
                "Драфта нет — только предварительная оценка по командам. "
                "Финальный вердикт после пиков."
            )

    if any(w in lower for w in ["сейчас играют", "лайв", "live", "текущие матчи", "кто играет"]):
        lives = await get_live_games()
        pro_lives = [g for g in lives if g.get("team_name_radiant") or g.get("team_name_dire")]
        if pro_lives:
            lines = ["Сейчас в лайве:"]
            for g in pro_lives[:5]:
                r = g.get("team_name_radiant") or "Radiant"
                d = g.get("team_name_dire") or "Dire"
                score = f"{g.get('radiant_score', 0)}:{g.get('dire_score', 0)}"
                lines.append(f"• {r} vs {d} | {score}")
            extra_parts.append("\n".join(lines))

    mentioned = find_heroes_in_text(text)
    if mentioned and not match_id:
        draft_ctx = await build_draft_context(mentioned)
        if draft_ctx:
            extra_parts.append(draft_ctx)
        extra_parts.append(
            f"Упомянутые герои: {', '.join(mentioned)}\n"
            "Это драфт — полный разбор + % на 10/20/30 + ставки BetBoom."
        )

    if any(w in lower for w in ["футбол", "теннис", "матч", "ставка", "тотал", "фаворит"]):
        extra_parts.append("Если это футбол/теннис — дай мнение по фавориту и тоталам.")

    extra = "\n\n".join(extra_parts)
    reply = await ask_margo(text, extra_context=extra)

    await message.answer(reply)

    if graph_bytes:
        photo = BufferedInputFile(graph_bytes, filename="probs.png")
        await message.answer_photo(photo, caption="На глаз, не догма.")


@dp.message(F.voice)
async def handle_voice(message: Message):
    await message.answer("Услышала. Но пока лучше текстом пиши, голос ещё не довёл.")


async def main():
    logger.info("Марго запускается...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
