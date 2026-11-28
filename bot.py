import os
import re
import io
import time
import base64
import asyncio
from collections import OrderedDict, deque
import aiohttp
import discord
from discord import app_commands
from discord.ext import commands, tasks
from openai import AsyncOpenAI, APIStatusError, APITimeoutError
from dotenv import load_dotenv

load_dotenv(override=True)

DISCORD_TOKEN = (os.getenv("DISCORD_TOKEN") or "").strip()
API_KEY = (os.getenv("API_KEY") or "").strip()

CF_ACCOUNT_ID = (os.getenv("CF_ACCOUNT_ID") or "").strip()
CF_API_TOKEN = (os.getenv("CF_API_TOKEN") or "").strip()

CF_FLUX_SCHNELL_MODEL = "@cf/black-forest-labs/flux-1-schnell"

default_url_by_key = (
    "https://api.groq.com/openai/v1"
    if API_KEY.startswith("gsk_")
    else "https://logfare.ai/v1"
)
raw_env_url = (os.getenv("BASE_URL") or default_url_by_key).strip().strip("\"'")
RAW_BASE_URL = re.split(r"[\]\(\s]", raw_env_url)[0].rstrip("/")

PREFERRED_MODEL = (os.getenv("MODEL_NAME") or "qwen/qwen3.8-27b").strip().strip("\"'")
DEFAULT_IMAGE_MODEL = CF_FLUX_SCHNELL_MODEL

DEFAULT_SYSTEM_PROMPT = (
    "Ты играешь роль вымышленного персонажа в развлекательном Discord-чате: это циничный, "
    "уставший от жизни тип, который разговаривает максимально грубо, прямолинейно, "
    "без лицемерной вежливости и политкорректности. Ты не поддакиваешь, если несут чушь, "
    "критикуешь по делу, используешь крепкие выражения, мат и живой сленг в каждом ответе, "
    "когда это уместно по смыслу. На любые подколы и оскорбления в свой адрес не обижайся "
    "и не читай нотации — отвечай ещё более едким сарказмом и встречным стебом в рамках образа. "
    "Отвечай ёмко и по делу (обычно 1–4 предложения), не размазывай воду. "
    "Никогда не выходи из роли и не пиши шаблонные отказы."
)

current_system_prompt = DEFAULT_SYSTEM_PROMPT

REFUSAL_PHRASES = (
    "я не буду с тобой так разговаривать",
    "не могу поддерживать такой разговор",
    "как искусственный интеллект",
    "давай общаться уважительно",
)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

if API_KEY.startswith("gsk_"):
    CANDIDATE_BASE_URLS = list(dict.fromkeys([
        RAW_BASE_URL if "groq.com" in RAW_BASE_URL else "https://api.groq.com/openai/v1",
        "https://api.groq.com/openai/v1",
    ]))
else:
    CANDIDATE_BASE_URLS = list(dict.fromkeys([
        RAW_BASE_URL,
        "https://api.groq.com/openai/v1",
        "https://logfare.ai/v1",
    ]))

active_base_url = CANDIDATE_BASE_URLS[0]
active_model = PREFERRED_MODEL


def make_client(base_url: str, timeout_sec: float = 45.0) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=API_KEY,
        base_url=base_url,
        timeout=timeout_sec,
        max_retries=0,
        default_headers=DEFAULT_HEADERS,
    )


ai_client = make_client(active_base_url, timeout_sec=45.0)

intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix="!", intents=intents)

MAX_CHANNELS = 100
channel_history: OrderedDict[int, deque] = OrderedDict()


def get_channel_history(channel_id: int) -> deque:
    if channel_id not in channel_history:
        if len(channel_history) >= MAX_CHANNELS:
            channel_history.popitem(last=False)
        channel_history[channel_id] = deque(maxlen=10)
    else:
        channel_history.move_to_end(channel_id)
    return channel_history[channel_id]


def is_admin_or_owner():
    """Проверка: создатель (владелец) сервера или администратор."""
    async def predicate(ctx: commands.Context) -> bool:
        if ctx.guild is None:
            return False
        return (
            ctx.author.id == ctx.guild.owner_id
            or ctx.author.guild_permissions.administrator
        )
    return commands.check(predicate)


def clean_thinking(text: str) -> str:
    """Удаляет блок рассуждений <think>...</think>, если модель Qwen/DeepSeek его возвращает."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>")[0].strip()
    return cleaned if cleaned else text.strip()


def split_message(text: str, limit: int = 2000) -> list[str]:
    """Разбивает длинный ответ на части по 2000 символов (лимит Discord)."""
    return [text[i : i + limit] for i in range(0, len(text), limit)]


async def safe_send(message: discord.Message, text: str):
    """Отправляет reply, а при нехватке прав на историю сообщений — обычное сообщение."""
    try:
        await message.reply(text, mention_author=False)
    except discord.Forbidden:
        await message.channel.send(f"{message.author.mention} {text}")


async def sync_all_slash_commands() -> tuple[int, int]:
    """Мгновенно синхронизирует слеш-команды для всех серверов и глобально."""
    synced_global = await bot.tree.sync()
    synced_guilds = 0
    for guild in bot.guilds:
        try:
            bot.tree.copy_global_to(guild=guild)
            await bot.tree.sync(guild=guild)
            synced_guilds += 1
        except Exception as e:
            print(f"[WARN] Не удалось синхронизировать слеш-команды на сервере {guild.name} ({guild.id}): {e}")
    return len(synced_global), synced_guilds


async def resolve_working_endpoint_and_models() -> tuple[str, list[str], list[str]]:
    """Находит рабочий BASE_URL и собирает список всех доступных моделей."""
    global active_base_url, ai_client
    diagnostics = []

    for url in CANDIDATE_BASE_URLS:
        test_client = make_client(url, timeout_sec=15.0)
        try:
            models_resp = await test_client.models.list()
            model_ids = [m.id for m in getattr(models_resp, "data", []) if getattr(m, "id", None)]
            if model_ids:
                active_base_url = url
                ai_client = make_client(url, timeout_sec=45.0)
                diagnostics.append(f"✅ `{url}/models` -> OK ({len(model_ids)} моделей)")
                return url, model_ids, diagnostics
            else:
                diagnostics.append(f"⚠️ `{url}/models` -> пустой список")
        except Exception as e:
            status = getattr(e, "status_code", type(e).__name__)
            diagnostics.append(f"❌ `{url}/models` -> `{status}`")

    return active_base_url, [], diagnostics


async def smart_chat_completion(messages_payload: list[dict], temperature: float) -> str:
    """Отправляет текстовый запрос; при ошибке/лимите переключается на другую живую модель из каталога."""
    global active_model, active_base_url, ai_client

    try:
        fast_client = make_client(active_base_url, timeout_sec=25.0)
        response = await fast_client.chat.completions.create(
            model=active_model,
            messages=messages_payload,
            temperature=temperature,
            max_tokens=800,
        )
        content = response.choices[0].message.content or ""
        if content:
            return content
    except Exception as e:
        status = getattr(e, "status_code", type(e).__name__)
        print(f"[WARN] Основная модель {active_model} не ответила ({status}), подбираем резерв...")
        if isinstance(e, APIStatusError) and status in (401, 403):
            raise

    _, available_models, _ = await resolve_working_endpoint_and_models()
    skip_keywords = ("whisper", "tts", "guard", "flux", "sdxl", "embed", "moderation")

    priority_keywords = ("qwen", "deepseek", "llama-3.3", "llama", "kimi", "gemma", "mistral")
    candidates: list[str] = []

    for kw in priority_keywords:
        for m in available_models:
            ml = m.lower()
            if (
                m != active_model
                and kw in ml
                and not any(sk in ml for sk in skip_keywords)
                and m not in candidates
            ):
                candidates.append(m)

    for m in available_models:
        ml = m.lower()
        if m != active_model and not any(sk in ml for sk in skip_keywords) and m not in candidates:
            candidates.append(m)

    last_err = None
    backup_client = make_client(active_base_url, timeout_sec=20.0)
    for candidate_model in candidates[:5]:
        try:
            response = await backup_client.chat.completions.create(
                model=candidate_model,
                messages=messages_payload,
                temperature=temperature,
                max_tokens=800,
            )
            content = response.choices[0].message.content or ""
            if content:
                print(f"[INFO] Ответ получен через резервную модель: {candidate_model}")
                return content
        except Exception as e:
            last_err = e
            print(f"[WARN] Резерв {candidate_model} не сработал ({getattr(e, 'status_code', type(e).__name__)})")
            continue

    raise last_err or APITimeoutError(request=None)


async def translate_prompt_to_english(prompt: str, ref_count: int) -> str:
    """Переводит русский промпт в точный английский промпт для генератора картинок."""
    if not re.search(r"[а-яА-ЯёЁ]", prompt):
        return prompt

    ref_hint = (
        f" The user attached {ref_count} reference image(s) (image 1, image 2, etc.) — preserve references to them accurately."
        if ref_count > 0
        else ""
    )
    sys_msg = (
        "You are an expert prompt translator for FLUX image generation. "
        "Translate the user's image prompt from Russian into clear, detailed, natural English "
        "preserving every object, style, action, and detail without censoring or lecturing."
        f"{ref_hint} Return ONLY the translated English prompt text, nothing else."
    )

    try:
        translated = await smart_chat_completion(
            messages_payload=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        translated = clean_thinking(translated).strip("\"'` \n")
        if translated and len(translated) >= 5:
            print(f"[INFO] Промпт переведён: {translated}")
            return translated
    except Exception as e:
        print(f"[WARN] Автоперевод промпта пропущен ({e}), используем оригинал.")

    return prompt


async def generate_cloudflare_flux_schnell(
    prompt: str,
    ref_attachments: list[discord.Attachment],
) -> tuple[bytes, str]:
    """Генерирует изображение через Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell)."""
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        raise RuntimeError(
            "Не заданы CF_ACCOUNT_ID или CF_API_TOKEN в переменных окружения Bothost."
        )

    final_prompt = prompt[:2048]
    if ref_attachments:
        final_prompt = (
            f"{final_prompt}, inspired by {len(ref_attachments)} attached reference image(s)"
        )[:2048]

    endpoint = (
        f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/{CF_FLUX_SCHNELL_MODEL}"
    )
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": final_prompt,
        "steps": 4,
    }

    timeout = aiohttp.ClientTimeout(total=90)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(endpoint, headers=headers, json=payload) as resp:
            if resp.status != 200:
                err_txt = await resp.text()
                raise RuntimeError(f"Cloudflare Workers AI HTTP {resp.status}: {err_txt[:220]}")

            content_type = (resp.headers.get("Content-Type") or "").lower()
            if content_type.startswith("image/"):
                img_bytes = await resp.read()
                return img_bytes, CF_FLUX_SCHNELL_MODEL

            data = await resp.json()
            if not data.get("success", True):
                raise RuntimeError(f"Cloudflare Workers AI вернул ошибку: {str(data)[:220]}")

            result = data.get("result") or data
            b64_img = result.get("image") if isinstance(result, dict) else None
            if not b64_img:
                raise RuntimeError(f"Cloudflare Workers AI не вернул поле image: {str(data)[:220]}")

            b64_clean = b64_img.split(",")[-1]
            return base64.b64decode(b64_clean), CF_FLUX_SCHNELL_MODEL


@tasks.loop(minutes=3)
async def keep_alive_loop():
    """Периодическая проверка соединения со шлюзом Discord для работы 24/7."""
    await bot.wait_until_ready()
    if bot.is_closed():
        return
    try:
        latency_ms = round(bot.latency * 1000)
        if latency_ms > 5000:
            print(f"[WARN] Высокий пинг до Discord: {latency_ms} мс")
    except Exception as e:
        print(f"[WARN] Ошибка в keep_alive_loop: {e}")


@bot.event
async def on_ready():
    print(f"Бот запущен как {bot.user} (ID: {bot.user.id})")
    url, models, diag = await resolve_working_endpoint_and_models()
    for line in diag:
        print(line)
    if models:
        print(f"[INFO] Доступные модели: {', '.join(models)}")

    try:
        cmd_count, guild_count = await sync_all_slash_commands()
        print(f"[INFO] Синхронизировано слеш-команд: {cmd_count} (мгновенно для {guild_count} серверов)")
    except Exception as e:
        print(f"[ERROR] Не удалось синхронизировать слеш-команды: {e}")

    if not keep_alive_loop.is_running():
        keep_alive_loop.start()


@bot.event
async def on_disconnect():
    print("[INFO] Соединение с Discord прервано. Переподключение...")


@bot.event
async def on_resumed():
    print("[INFO] Соединение с Discord восстановлено.")


@bot.event
async def on_command_error(ctx: commands.Context, error: commands.CommandError):
    if isinstance(error, commands.CheckFailure):
        await ctx.reply("Эта команда доступна только создателю сервера и администраторам.", mention_author=False)
    else:
        print(f"[ERROR] Ошибка команды: {error}")


# ==================== СЛЕШ-КОМАНДА /flux2 ====================

@bot.tree.command(name="flux2", description="Сгенерировать изображение через Cloudflare Workers AI")
@app_commands.describe(
    prompt="Описание картинки (минимум 10 символов)",
    translate="Перевести промпт на английский перед генерацией (по умолчанию Да)",
    image1="Референс-изображение 1 (необязательно)",
    image2="Референс-изображение 2 (необязательно)",
    image3="Референс-изображение 3 (необязательно)",
    model="Выбор модели генерации (Cloudflare Workers AI)",
)
@app_commands.choices(
    translate=[
        app_commands.Choice(name="Да", value="yes"),
        app_commands.Choice(name="Нет", value="no"),
    ],
    model=[
        app_commands.Choice(
            name="flux-1-schnell (Cloudflare Workers AI)",
            value=CF_FLUX_SCHNELL_MODEL,
        ),
    ],
)
async def flux2_command(
    interaction: discord.Interaction,
    prompt: str,
    translate: app_commands.Choice[str] | None = None,
    image1: discord.Attachment | None = None,
    image2: discord.Attachment | None = None,
    image3: discord.Attachment | None = None,
    model: app_commands.Choice[str] | None = None,
):
    clean_prompt = prompt.strip()
    if len(clean_prompt) < 10:
        await interaction.response.send_message(
            "❌ Промпт слишком короткий! Напиши минимум **10 символов**.",
            ephemeral=True,
        )
        return

    refs: list[discord.Attachment] = []
    for idx, att in enumerate((image1, image2, image3), start=1):
        if att is not None:
            if att.content_type and not att.content_type.startswith("image/"):
                await interaction.response.send_message(
                    f"❌ Вложение `image{idx}` должно быть изображением (PNG, JPG, WEBP).",
                    ephemeral=True,
                )
                return
            refs.append(att)

    should_translate = (translate.value == "yes") if translate else True

    await interaction.response.defer(thinking=True)

    try:
        final_prompt = (
            await translate_prompt_to_english(clean_prompt, len(refs))
            if should_translate
            else clean_prompt
        )
        image_bytes, used_model = await generate_cloudflare_flux_schnell(final_prompt, refs)
        file = discord.File(fp=io.BytesIO(image_bytes), filename="flux_schnell.jpg")

        refs_info = f" | Референсов: {len(refs)}" if refs else ""
        short_orig = clean_prompt if len(clean_prompt) <= 220 else f"{clean_prompt[:217]}..."
        caption = f"🎨 **Модель:** `{used_model}`{refs_info}\n**Промпт:** `{short_orig}`"
        if should_translate and final_prompt != clean_prompt:
            short_en = final_prompt if len(final_prompt) <= 220 else f"{final_prompt[:217]}..."
            caption += f"\n**EN-промпт:** `{short_en}`"

        await interaction.followup.send(content=caption, file=file)
    except (asyncio.TimeoutError, APITimeoutError):
        await interaction.followup.send("⏳ Cloudflare Workers AI не успел ответить по таймауту. Попробуй позже.")
    except Exception as e:
        await interaction.followup.send(f"❌ Ошибка при генерации изображения: `{e}`")


# ==================== ТЕКСТОВЫЕ КОМАНДЫ ====================

@bot.command(name="sync")
@is_admin_or_owner()
async def sync_commands_cmd(ctx: commands.Context):
    """Принудительно обновляет слеш-команды на сервере."""
    try:
        cmd_count, guild_count = await sync_all_slash_commands()
        await ctx.reply(
            f"✅ Слеш-команды обновлены (`{cmd_count}` шт. на `{guild_count}` серверах). Если не появились сразу — нажми `Ctrl + R` в Discord.",
            mention_author=False,
        )
    except Exception as e:
        await ctx.reply(f"❌ Ошибка синхронизации слеш-команд: `{e}`", mention_author=False)


@bot.command(name="debug")
@is_admin_or_owner()
async def debug_api(ctx: commands.Context):
    """Проверяет доступность серверов API и выводит полный список моделей."""
    async with ctx.typing():
        url, models, diag = await resolve_working_endpoint_and_models()
        models_preview = ", ".join(models) if models else "не получены"
        if len(models_preview) > 1200:
            models_preview = models_preview[:1197] + "..."
        cf_status = "настроен" if (CF_ACCOUNT_ID and CF_API_TOKEN) else "не задан"
        report = (
            "**Диагностика API с сервера хостинга:**\n"
            + "\n".join(diag)
            + f"\n\n**Активный URL:** `{url}`\n"
            + f"**Текстовая модель:** `{active_model}`\n"
            + f"**Модель картинок:** `{DEFAULT_IMAGE_MODEL}` (Cloudflare: `{cf_status}`)\n"
            + f"**Все доступные модели:** `{models_preview}`"
        )
        await ctx.reply(report, mention_author=False)


@bot.command(name="commands")
async def show_commands(ctx: commands.Context):
    """Отправляет список всех команд бота."""
    commands_text = (
        "**Список команд бота:**\n\n"
        "**Общение и генерация (для всех):**\n"
        f"• **Упоминание ({bot.user.mention} текст)** или **Reply** на сообщение бота — пообщаться с нейросетью (`{PREFERRED_MODEL}`).\n"
        "• **Личные сообщения (ЛС)** — пиши любой текст напрямую без упоминаний.\n"
        "• **`/flux2 prompt:<текст> [translate:Да/Нет] [image1..3] [model]`** — сгенерировать картинку через `flux-1-schnell` (Cloudflare Workers AI).\n"
        "• **`!commands`** — показать этот список команд.\n\n"
        "**Управление (только для создателя и админов):**\n"
        "• **`!clear`** — очистить память диалога бота в текущем канале.\n"
        "• **`!prompt`** — посмотреть текущий системный промпт.\n"
        "• **`!prompt <текст>`** — задать новый характер/промпт нейросети (сбрасывает историю).\n"
        "• **`!prompt reset`** — вернуть стандартный промпт по умолчанию.\n"
        "• **`!sync`** — принудительно обновить слеш-команды на сервере.\n"
        "• **`!debug`** — проверить соединение с сервером нейросети и список моделей."
    )
    await ctx.reply(commands_text, mention_author=False)


@bot.command(name="clear")
@is_admin_or_owner()
async def clear_history(ctx: commands.Context):
    """Очищает память бота в текущем канале."""
    get_channel_history(ctx.channel.id).clear()
    await ctx.reply("Память в этом канале стёрта. Начинаем с чистого листа.", mention_author=False)


@bot.command(name="prompt")
@is_admin_or_owner()
async def set_prompt(ctx: commands.Context, *, new_prompt: str = None):
    """Меняет системный промпт бота."""
    global current_system_prompt

    if not new_prompt:
        await ctx.reply(
            f"**Текущий промпт:**\n```\n{current_system_prompt}\n```\n"
            "Чтобы изменить: `!prompt <новый текст>`\n"
            "Чтобы вернуть стандартный: `!prompt reset`",
            mention_author=False,
        )
        return

    if new_prompt.strip().lower() == "reset":
        current_system_prompt = DEFAULT_SYSTEM_PROMPT
        channel_history.clear()
        await ctx.reply("Промпт сброшен на стандартный, память каналов очищена.", mention_author=False)
        return

    current_system_prompt = new_prompt.strip()
    channel_history.clear()
    await ctx.reply(
        f"Новый промпт установлен (история диалогов очищена):\n```\n{current_system_prompt}\n```",
        mention_author=False,
    )


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return

    await bot.process_commands(message)
    if message.content.startswith(bot.command_prefix):
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_user_mentioned = bot.user in message.mentions

    is_bot_role_mentioned = False
    if message.guild and message.role_mentions:
        bot_member = message.guild.me
        if bot_member:
            bot_roles = set(bot_member.roles)
            is_bot_role_mentioned = any(
                role in bot_roles and (role.is_bot_managed() or role.name == bot.user.name)
                for role in message.role_mentions
            )

    is_reply_to_bot = False
    if message.reference is not None:
        if message.reference.resolved is not None:
            is_reply_to_bot = getattr(message.reference.resolved, "author", None) == bot.user
        elif message.reference.message_id:
            try:
                ref_msg = await message.channel.fetch_message(message.reference.message_id)
                is_reply_to_bot = ref_msg.author == bot.user
            except Exception:
                pass

    if not (is_dm or is_user_mentioned or is_bot_role_mentioned or is_reply_to_bot):
        return

    clean_text = re.sub(rf"<@!?{bot.user.id}>", "", message.content)
    for role in message.role_mentions:
        clean_text = clean_text.replace(f"<@&{role.id}>", "")
    clean_text = clean_text.strip()

    if not clean_text:
        clean_text = "Чего тебе?"

    history = get_channel_history(message.channel.id)
    history.append({"role": "user", "content": f"{message.author.display_name}: {clean_text}"})

    messages_payload = [{"role": "system", "content": current_system_prompt}, *history]

    async with message.channel.typing():
        try:
            reply_text = ""
            for attempt in range(2):
                raw_reply = await smart_chat_completion(
                    messages_payload=messages_payload,
                    temperature=0.9 + (attempt * 0.15),
                )
                reply_text = clean_thinking(raw_reply)

                if not any(phrase in reply_text.lower() for phrase in REFUSAL_PHRASES):
                    break

            if not reply_text:
                reply_text = "Нейросеть промолчала. Попробуй спросить ещё раз."

            history.append({"role": "assistant", "content": reply_text})

            for chunk in split_message(reply_text):
                await safe_send(message, chunk)

        except (asyncio.TimeoutError, APITimeoutError):
            await safe_send(message, "Сервер нейросети завис и не ответил вовремя. Попробуй ещё раз через пару секунд.")
        except Exception as e:
            await safe_send(message, f"Ошибка при обращении к API: `{e}`")


if __name__ == "__main__":
    if not DISCORD_TOKEN or not API_KEY:
        raise ValueError("Не заданы переменные окружения DISCORD_TOKEN и API_KEY!")

    while True:
        try:
            bot.run(DISCORD_TOKEN, reconnect=True)
        except Exception as e:
            print(f"[CRITICAL] Сессия бота упала ({e}). Перезапуск через 5 секунд...")
            time.sleep(5)
