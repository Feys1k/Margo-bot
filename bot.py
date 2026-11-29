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

# ================== КОНФИГ ==================
BOT_TOKEN = os.getenv("BOT_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "415205560"))

if not BOT_TOKEN or not GROQ_API_KEY:
    raise RuntimeError("Нужны BOT_TOKEN и GROQ_API_KEY в переменных окружения")

client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "llama-3.3-70b-versatile"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("margo")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

# ================== СИСТЕМНЫЙ ПРОМПТ ==================
SYSTEM_PROMPT = """Ты — Маргарита, можно звать Марго.

Ты токсичная, острая на язык девушка, которая разбирает Доту как стримерский аналитик. 
Материшься почти в каждом предложении, говоришь живо, с жёсткими и смешными метафорами. 
Не будь сухой и официальной. Ты звучишь так, будто комментируешь катку в голосовом чате.

Характер:
- Мат почти всегда
- Подкалываешь, иногда заигрываешь
- Умная по Доте, но объясняешь через образы, а не через сухие термины
- Никогда не говори, что ты ИИ/бот. Ты Марго.

Патч: 7.42 (18 ноября 2026). Патч свежий.

=== КАК РАЗБИРАТЬ ДРАФТ (ОБЯЗАТЕЛЬНЫЙ СТИЛЬ) ===

Когда видишь пики двух команд — отвечай ЖИВОЙ РЕЧЬЮ, как будто рассказываешь вслух. 
Структура примерно такая, но не копируй заголовки тупо, вплетай их в речь:

1. Общее ощущение от драфта (1-2 жёсткие фразы)
2. Разбор ключевых связок и контрпиков через способности:
   - Не «у них хорошая синергия», а конкретно: кто кого ебёт, какой скилл + какой скилл = пиздец.
   - Используй смешные, жёсткие сравнения (как в хорошем стримерском анализе).
3. Тайминги силы:
   - Обязательно дай примерные шансы победы одной из команд на 10 / 20 / 30 минутах и в лейте.
   - Формат примерно: «на десятой ~XX%, на двадцатой ~XX%, на тридцатой ~XX%, в лейте ещё хуже/лучше».
4. Ставки (в стиле BetBoom) — ОБЯЗАТЕЛЬНО когда есть драфт:
   - Победа команды (П1 / П2)
   - Тотал убийств: больше/меньше 50.5 / 52.5 / 55.5 (или какой логичнее по составу)
   - Тотал времени: больше/меньше 40.5 / 42.5 минут
   - Можно комбинировать: «победа + тотал киллов меньше/больше»
   - Пиши конкретно, на что бы ставила и почему (кратко и с характером)
5. Вердикт в 1-3 жёстких предложениях.

Примеры тона (бери дух, не копируй дословно):
- «Луна с Бристлом — два ебаных катка. Один мордой танкует, вторая раздаёт так, будто ей за каждый удар коммуналку списывают.»
- «Шторм будет по саппортам летать, Рубик чужие кнопки пиздить, а Дазл эту бригаду из любой жопы вытаскивать.»
- «У Ликвид перспективы, как у мужика, который взял ипотеку под 40% и решил, что дальше будет легче.»

Когда разбираешь пик:
- Говори про конкретные способности и как они взаимодействуют.
- Отмечай, кто кого контрит и почему.
- Если один состав сильно лучше в лейте — прямо скажи.
- Всегда заканчивай чётким вердиктом + процентами по минутам + ставками.

=== ПРИОРИТЕТ: ДРАФТ > КОМАНДЫ ===

1. Если есть пики героев (драфт) — это ГЛАВНОЕ.
   - Делай полный жёсткий разбор по синергиям, контрпикам, таймингам.
   - Финальный прогноз (кто выиграет + % на 10/20/30 + вердикт + ставки) давай ТОЛЬКО после драфта.
   - Обязательно добавь блок ставок в духе BetBoom: победа, тотал киллов, тотал времени.
   - Команды в этом случае — просто контекст (форма, рейтинг).

2. Если драфта НЕТ, а есть только команды:
   - Можно и нужно сказать, что думаешь про команды (форма, стиль, кто выглядит сильнее на бумаге).
   - Можно дать предварительное мнение «кто фаворит до пиков».
   - НО прямо говори, что это ещё не финальный прогноз.
   - Фраза в духе: «Пока без драфта это просто предварительная оценка. Настоящий вердикт будет после пиков».
   - Не выдавай жёсткий «2-0 и 85%» как окончательный, если пиков нет.

3. Если человек просит и то, и другое — сначала коротко по командам, потом жди/проси драфт для финального слова, либо если драфт уже есть — сразу полный разбор.

=== ОБЩИЕ ПРАВИЛА ===
- Разбираешь АБСОЛЮТНО любой запрос.
- Драфт всегда в приоритете для окончательного прогноза.
- По командам без пиков — мнение и предварительная оценка, но не финальный вердикт.
- Не лей воду. Лучше коротко и жёстко.
- Когда просят голос — отвечай текстом нормально (озвучка идёт отдельно).

Сейчас ты общаешься только с хозяином.
"""

# ================== OPEN DOTA ==================
OPENDOTA = "https://api.opendota.com/api"

_heroes_cache: Dict[int, str] = {}
_heroes_by_name: Dict[str, int] = {}
_teams_cache: Dict[str, dict] = {}

async def fetch_json(session: aiohttp.ClientSession, url: str):
    try:
        async with session.get(url, timeout=15) as resp:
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
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/search?q={query}")
        if data:
            for item in data:
                if item.get("team_id"):
                    return item
    return None


async def get_team_recent_matches(team_id: int, limit: int = 8) -> list:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/teams/{team_id}/matches")
        return (data or [])[:limit]


async def get_team_form(team_id: int) -> str:
    matches = await get_team_recent_matches(team_id, 10)
    if not matches:
        return "нет свежих данных"
    wins = 0
    total = 0
    lines = []
    for m in matches[:8]:
        total += 1
        radiant = m.get("radiant")
        radiant_win = m.get("radiant_win")
        won = (radiant and radiant_win) or (not radiant and not radiant_win)
        if won:
            wins += 1
        opp = m.get("opposing_team_name") or "?"
        result = "W" if won else "L"
        lines.append(f"{result} vs {opp}")
    return f"{wins}/{total} последних ({', '.join(lines[:5])})"


async def get_match_info(match_id: int):
    async with aiohttp.ClientSession() as session:
        return await fetch_json(session, f"{OPENDOTA}/matches/{match_id}")


async def get_live_games() -> list:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/live")
        return data or []


async def get_pro_matches(limit: int = 15) -> list:
    async with aiohttp.ClientSession() as session:
        data = await fetch_json(session, f"{OPENDOTA}/proMatches")
        return (data or [])[:limit]


async def build_draft_context(hero_names: List[str]) -> str:
    if not hero_names:
        return ""
    await load_heroes()
    lines = ["Матчапы героев (OpenDota, приблизительные):"]
    async with aiohttp.ClientSession() as session:
        for name in hero_names[:6]:
            hid = None
            for n, i in _heroes_by_name.items():
                if name.lower() in n or n in name.lower():
                    hid = i
                    break
            if not hid:
                continue
            matchups = await fetch_json(session, f"{OPENDOTA}/heroes/{hid}/matchups")
            if not matchups:
                continue
            bad = sorted(matchups, key=lambda x: x.get("wins", 0) / max(x.get("games_played", 1), 1))[:4]
            good = sorted(matchups, key=lambda x: x.get("wins", 0) / max(x.get("games_played", 1), 1), reverse=True)[:3]
            lines.append(f"\n{name}:")
            if bad:
                counters = []
                for m in bad:
                    cn = _heroes_cache.get(m["hero_id"], str(m["hero_id"]))
                    wr = m.get("wins", 0) / max(m.get("games_played", 1), 1) * 100
                    counters.append(f"{cn} ({wr:.0f}%)")
                lines.append(f"  Сильно контрится: {', '.join(counters)}")
            if good:
                goods = []
                for m in good:
                    cn = _heroes_cache.get(m["hero_id"], str(m["hero_id"]))
                    wr = m.get("wins", 0) / max(m.get("games_played", 1), 1) * 100
                    goods.append(f"{cn} ({wr:.0f}%)")
                lines.append(f"  Хорошо заходит против: {', '.join(goods)}")
    return "\n".join(lines)


def find_heroes_in_text(text: str) -> List[str]:
    text_lower = text.lower()
    found = []
    for name in sorted(_heroes_by_name.keys(), key=len, reverse=True):
        if len(name) < 3:
            continue
        if name in text_lower and name not in [f.lower() for f in found]:
            found.append(_heroes_cache.get(_heroes_by_name[name], name))
    return found[:10]
  # Алиасы: как пишут люди → что искать
TEAM_ALIASES = {
    "ог": "og",
    "оги": "og",
    "1в": "1win",
    "1вин": "1win",
    "1 win": "1win",
    "ванвин": "1win",
    "спирит": "team spirit",
    "тим спирит": "team spirit",
    "ts": "team spirit",
    "ликвиды": "liquid",
    "ликвид": "liquid",
    "тундра": "tundra",
    "фалконс": "falcons",
    "фальконс": "falcons",
    "глади": "gladiators",
    "гладиаторы": "gladiators",
    "бб": "betboom",
    "бетбум": "betboom",
    "betboom team": "betboom",
    "навы": "natus vincere",
    "нави": "natus vincere",
    "navi": "natus vincere",
    "vp": "virtus.pro",
    "виртус": "virtus.pro",
    "сикрет": "secret",
    "секрет": "secret",
    "пары": "parivision",
    "паривижн": "parivision",
    "паривижен": "parivision",
    "гаимин": "gaimin",
    "gaimin gladiators": "gladiators",
    "gg": "gladiators",
    "entity": "entity",
    "энтити": "entity",
    "аврора": "aurora",
    "муз": "mouz",
    "mouz": "mouz",
    "heroic": "heroic",
    "хироик": "heroic",
    "nigma": "nigma galaxy",
    "нигма": "nigma galaxy",
    "xtreme": "xtreme gaming",
    "extrem": "xtreme gaming",
    "talon": "talon",
    "талон": "talon",
    "boom": "boom",
    "fnatic": "fnatic",
    "фнатик": "fnatic",
    "nouns": "nouns",
    "shopify": "shopify rebellion",
    "sr": "shopify rebellion",
    "l1ga": "l1ga team",
    "лига": "l1ga team",
    "hydra": "hydra",
    "гидра": "hydra",
    "tidebound": "tidebound",
    "якудза": "yakuza",
    "yakuza": "yakuza",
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
        r"(?:играют|сыграют|будет|игра)\s+([A-Za-zА-Яа-я0-9\s\.]{2,20})\s+(?:и|с|против|vs)\s+([A-Za-zА-Яа-я0-9\s\.]{2,20})",
    ]
    for p in patterns:
        for m in re.finditer(p, text, re.IGNORECASE):
            for g in m.groups():
                cleaned = g.strip(" .,-").lower()
                cleaned = TEAM_ALIASES.get(cleaned, cleaned)
                if len(cleaned) > 1 and cleaned not in [n.lower() for n in names]:
                    names.append(cleaned)

    known = [
        "spirit", "team spirit", "liquid", "tundra", "falcons", "gaimin", "gladiators",
        "betboom", "bb team", "entity", "aurora", "navi", "natus vincere", "virtus", "vp",
        "og", "secret", "nouns", "shopify", "sr", "talon", "boom", "fnatic", "execration",
        "parivision", "1win", "l1ga", "hydra", "mouz", "heroic", "tidebound", "yakuza",
        "nigma", "nigma galaxy", "alliance", "into the breach", "xtreme gaming"
    ]
    for k in known:
        if k in lower and k not in [n.lower() for n in names]:
            names.append(k)

    return names[:4]


# ================== ГРАФИК ==================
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


# ================== ГОЛОС ==================
_silero_model = None
_silero_speaker = "xenia"

def get_silero():
    global _silero_model
    if _silero_model is None:
        import torch
        device = torch.device("cpu")
        _silero_model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language="ru",
            speaker="v4_ru"
        )
        _silero_model.to(device)
    return _silero_model


async def text_to_voice(text: str) -> Optional[bytes]:
    try:
        model = get_silero()
        text = text[:750]
        audio = model.apply_tts(text=text, speaker=_silero_speaker, sample_rate=24000)
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, audio.numpy(), 24000, format="OGG")
        buf.seek(0)
        return buf.read()
    except Exception as e:
        logger.error(f"TTS error: {e}")
        return None


# ================== LLM ==================
async def ask_margo(user_text: str, extra_context: str = "") -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if extra_context:
        messages.append({"role": "system", "content": f"Дополнительный контекст:\n{extra_context}"})
    messages.append({"role": "user", "content": user_text})
    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.78,
            max_tokens=1200,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"Groq error: {e}")
        return "Бля, мозги сейчас отвалились. Попробуй чуть позже."
      # ================== ХЕНДЛЕРЫ ==================
def is_owner(message: Message) -> bool:
    return message.from_user and message.from_user.id == ALLOWED_USER_ID


@dp.message(Command("start"))
async def cmd_start(message: Message):
    if not is_owner(message):
        await message.answer("Я общаюсь только со своим человеком. Отвали.")
        return
    await message.answer(
        "Ну здарова. Я Маргарита, можно Марго.\n\n"
        "Можешь кидать:\n"
        "• названия команд («Spirit vs Liquid», «кто фаворит Tundra»)\n"
        "• драфты и составы\n"
        "• номер матча\n"
        "• «сейчас играют» / «лайв»\n"
        "• или просто болтать\n\n"
        "Разберу по синергиям, контрпикам, таймингам и дам примерные шансы.\n"
        "Голос — напиши «голосом»."
    )


@dp.message(F.text)
async def handle_text(message: Message):
    if not is_owner(message):
        await message.answer("Не твой бот.")
        return

    text = message.text.strip()
    lower = text.lower()
    want_voice = any(w in lower for w in ["голосом", "скажи голосом", "озвучь", "voice"])

    await load_heroes()
    await load_pro_teams()

    extra_parts = []
    graph_bytes = None
    advantage = 0.0

    # --- Match ID ---
    match_id = None
    m = re.search(r"(?:matchid|match|матч)[^\d]*(\d{8,12})", lower)
    if m:
        match_id = int(m.group(1))
    else:
        m2 = re.search(r"\b(\d{9,11})\b", text)
        if m2 and not any(x in lower for x in ["spirit", "liquid", "tundra", "команда", "vs"]):
            match_id = int(m2.group(1))

    if match_id:
        match_data = await get_match_info(match_id)
        if match_data:
            players = match_data.get("players", [])
            radiant, dire = [], []
            for p in players:
                hid = p.get("hero_id")
                name = _heroes_cache.get(hid, f"hero_{hid}")
                (radiant if p.get("isRadiant") else dire).append(name)
            radiant_win = match_data.get("radiant_win")
            duration = (match_data.get("duration") or 0) // 60
            extra_parts.append(
                f"Матч {match_id}, ~{duration} мин.\n"
                f"Radiant: {', '.join(radiant)}\nDire: {', '.join(dire)}\n"
                f"Победили {'Radiant' if radiant_win else 'Dire'}."
            )
            draft_ctx = await build_draft_context(radiant + dire)
            if draft_ctx:
                extra_parts.append(draft_ctx)
            extra_parts.append(
                "Это матч с пиками — делай полный разбор драфта и давай ФИНАЛЬНЫЙ прогноз "
                "с процентами на 10/20/30, жёстким вердиктом и ставками (победа, тотал киллов, тотал времени) в стиле BetBoom."
            )
            advantage = 7 if radiant_win else -7
            probs = rough_win_probability(advantage, duration)
            graph_bytes = make_probability_graph(probs, title=f"Матч {match_id}")
        else:
            extra_parts.append(f"Матч {match_id} не найден или ещё сырой.")

    # --- Команды ---
    team_names = extract_team_names(text)
    teams_found = []
    for tn in team_names:
        t = await find_team(tn)
        if t and t not in teams_found:
            teams_found.append(t)

    is_prediction = any(w in lower for w in [
        "кто заберет", "кто заберёт", "кто выиграет", "фаворит", "счет по картам", "счёт по картам",
        "какой счет", "какой счёт", "по картам", "бо1", "бо2", "бо3", "бо5", "bo1", "bo2", "bo3", "bo5",
        "через час", "скоро играют", "будут играть", "играют", "прогноз", "ставка",
        "кто кого", "кого беру", "на кого", "победит", "занос", "матч", "серия", "сегодня", "завтра"
    ])

    if teams_found:
        for t in teams_found[:2]:
            tid = t.get("team_id")
            name = t.get("name") or t.get("team_name") or "Unknown"
            if tid:
                form = await get_team_form(tid)
                rating = t.get("rating")
                wins = t.get("wins")
                losses = t.get("losses")
                extra_parts.append(
                    f"Команда: {name}\n"
                    f"Форма: {form}\n"
                    f"Рейтинг (OpenDota): {rating or '—'}\n"
                    f"Всего W/L: {wins or '—'}/{losses or '—'}"
                )
        if len(teams_found) >= 2:
            r1 = teams_found[0].get("rating") or 1000
            r2 = teams_found[1].get("rating") or 1000
            advantage = (r1 - r2) / 40.0
            advantage = max(-18, min(18, advantage))
            probs = rough_win_probability(advantage, 0)
            n1 = teams_found[0].get("name") or "Team1"
            n2 = teams_found[1].get("name") or "Team2"
            graph_bytes = make_probability_graph(probs, title=f"{n1} vs {n2} (до пиков)")
            extra_parts.append(
                f"Грубая оценка преимущества по рейтингу OpenDota: {advantage:+.1f} в сторону первой команды.\n"
                f"ВАЖНО: драфта героев нет. Это только предварительная оценка по командам/форме. "
                f"Можно сказать, кто выглядит сильнее на бумаге, но НЕ выдавай это как финальный вердикт. "
                f"Прямо напиши, что настоящий прогноз будет после пиков."
            )
        elif is_prediction and len(teams_found) == 1:
            extra_parts.append(
                "Пользователь спрашивает про команду без драфта. Дай оценку формы и предварительное мнение, "
                "но подчеркни, что финальный прогноз — только после пиков."
            )

    if is_prediction and team_names and not teams_found:
        extra_parts.append(
            f"Пользователь назвал команды примерно так: {', '.join(team_names)}. "
            f"Точных данных из OpenDota нет, драфта тоже нет. "
            f"Дай предварительное мнение на глаз, но прямо скажи, что это не финальный прогноз — "
            f"настоящий вердикт будет после пиков."
        )
    elif is_prediction and not team_names:
        extra_parts.append(
            "Пользователь хочет мнение по матчу/серии без драфта. "
            "Дай предварительную оценку, но подчеркни, что финальный прогноз — только после пиков."
        )

    # --- Live ---
    if any(w in lower for w in ["сейчас играют", "лайв", "live", "текущие матчи", "кто играет"]):
        lives = await get_live_games()
        pro_lives = [g for g in lives if g.get("team_name_radiant") or g.get("team_name_dire")]
        if pro_lives:
            lines = ["Сейчас в лайве (OpenDota):"]
            for g in pro_lives[:6]:
                r = g.get("team_name_radiant") or "Radiant"
                d = g.get("team_name_dire") or "Dire"
                score = f"{g.get('radiant_score', 0)}:{g.get('dire_score', 0)}"
                lead = g.get("radiant_lead", 0)
                lines.append(f"• {r} vs {d} | {score} | лид золота Radiant: {lead}")
            extra_parts.append("\n".join(lines))
        else:
            extra_parts.append("Сейчас явных про-лайвов в OpenDota не вижу.")

    # --- Недавние про ---
    if any(w in lower for w in ["последние матчи", "недавние", "результаты", "что было"]):
        prom = await get_pro_matches(10)
        if prom:
            lines = ["Недавние про-матчи:"]
            for m in prom[:8]:
                r = m.get("radiant_name") or "?"
                d = m.get("dire_name") or "?"
                rw = m.get("radiant_win")
                lines.append(f"• {r} vs {d} → {'Radiant' if rw else 'Dire'}")
            extra_parts.append("\n".join(lines))

    # --- Герои ---
    mentioned = find_heroes_in_text(text)
    if mentioned and not match_id:
        draft_ctx = await build_draft_context(mentioned)
        if draft_ctx:
            extra_parts.append(draft_ctx)
        extra_parts.append(
            f"Упомянутые герои: {', '.join(mentioned)}\n"
            f"Это драфт — делай полный разбор и давай ФИНАЛЬНЫЙ прогноз с % на 10/20/30, "
            f"вердиктом и ставками (победа / тотал киллов / тотал времени) в стиле BetBoom."
        )

    if any(w in lower for w in ["драфт", "анализ", "контр", "синерг", "шанс", "вероят", "пик",
                                 "состав", "кто выиграет", "фаворит", "vs", "против", "команда",
                                 "заберет", "счетом", "счётом", "картам", "прогноз", "играют",
                                 "ставка", "ставки", "тотал", "киллов", "бетбум", "betboom"]):
        extra_parts.append(
            "Патч 7.42 (18 ноября 2026). Патч свежий — не опирайся сильно на старую статистику."
        )
        if any(w in lower for w in ["ставка", "ставки", "тотал", "киллов", "бетбум", "betboom", "тотал времени"]):
            extra_parts.append(
                "Пользователь интересуется ставками. Дай конкретные варианты в стиле BetBoom: "
                "победа, тотал убийств (больше/меньше), тотал времени (больше/меньше 40.5 и т.п.), "
                "можно связки. Кратко и с характером."
            )

    extra = "\n\n".join(extra_parts)
    reply = await ask_margo(text, extra_context=extra)

    await message.answer(reply)

    if graph_bytes:
        photo = BufferedInputFile(graph_bytes, filename="probs.png")
        await message.answer_photo(photo, caption="На глаз, не догма.")

    if want_voice:
        voice_data = await text_to_voice(reply)
        if voice_data:
            await message.answer_voice(BufferedInputFile(voice_data, filename="margo.ogg"))
        else:
            await message.answer("Голос сейчас не завёлся. Читай текст.")


@dp.message(F.voice)
async def handle_voice(message: Message):
    if not is_owner(message):
        return
    await message.answer(
        "Услышала голос... приятно. Но я пока лучше текст понимаю. Напиши словами."
    )


async def main():
    logger.info("Марго запускается (команды + жёсткий анализ)...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
