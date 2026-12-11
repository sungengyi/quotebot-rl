"""RL (contextual bandit) quote bot.  Run:  python bot.py"""
import asyncio
import logging
import os
import re
import time

import discord
import numpy as np
from discord import app_commands
from discord.ext import tasks
from dotenv import load_dotenv

from bandit import Bandit, embed, features, text_reward
from parsing import clean, parse_line
from store import Store
from weights import weight, WEIGHTS

load_dotenv()
TOKEN = os.environ["DISCORD_TOKEN"]
QUOTE_CHANNEL = os.getenv("QUOTE_CHANNEL", "")
QUOTES_CHANNEL = os.getenv("QUOTES_CHANNEL", "quotes")   # where users post quotes
GUILD_ID = os.getenv("GUILD_ID")
WINDOW = int(os.getenv("WINDOW_SECONDS", "1800"))
EPS = float(os.getenv("EPS_UNIFORM", "0.1"))
CTX_MSGS = 10          # how many recent human messages form the context
CLIP = float(os.getenv("REWARD_CLIP", "2"))   # max |reward| per draw
NO_REPEAT = 25         # don't repeat a quote drawn in the last N draws in this channel
FEEDBACK_SECS = 300    # free-text "good one" counts for a quote posted in the last 5 min

logging.basicConfig(level=logging.INFO)
store = Store("quotes.db")
bandit = Bandit("bandit.npz")


class Bot(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True      # privileged: enable in the Developer Portal too
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self):
        if GUILD_ID:
            g = discord.Object(id=int(GUILD_ID))
            self.tree.copy_global_to(guild=g)
            await self.tree.sync(guild=g)
        else:
            await self.tree.sync()
        finalize.start()


bot = Bot()


# ------------------------------------------------------------------ commands
@bot.tree.command(name="rlquote", description="Draw a quote that fits the recent conversation")
async def rlquote(inter: discord.Interaction):
    if QUOTE_CHANNEL and getattr(inter.channel, "name", None) != QUOTE_CHANNEL:
        await inter.response.send_message(f"Use this in #{QUOTE_CHANNEL}.", ephemeral=True)
        return
    await inter.response.defer()

    msgs = []
    async for m in inter.channel.history(limit=60):
        if not m.author.bot and clean(m.content):
            msgs.append(clean(m.content))
            if len(msgs) >= CTX_MSGS:
                break
    ctx_text = "\n".join(msgs)[:1500]            # newest first, so truncation keeps the newest

    quotes, Q = store.load_quotes()
    if not quotes:
        await inter.followup.send("No quotes yet. Add some with /addquote or run bootstrap.py.")
        return
    ids = [r["id"] for r in quotes]
    recent = set(store.recent_qids(inter.channel_id, min(NO_REPEAT, len(ids) - 1)))
    exclude = [i for i, qid in enumerate(ids) if qid in recent]

    def run():
        c = embed([ctx_text or "hello"])[0]
        if np.random.rand() < EPS:
            pool = [i for i in range(len(ids)) if i not in set(exclude)] or list(range(len(ids)))
            i = int(np.random.choice(pool))
            return i, features(c, Q[i:i + 1])[0], 1
        i, phi = bandit.choose(c, Q, exclude)
        return i, phi, 0

    i, phi, uniform = await asyncio.to_thread(run)
    q = quotes[i]
    body = f"“{q['text']}”" + (f" -{q['author']}" if q["author"] else "")
    embed_msg = discord.Embed(title="✨ RL Quote", description=body, color=0xF1C40F)
    sent = await inter.followup.send(embed=embed_msg, wait=True)
    store.add_pending(sent.id, inter.channel_id, q["id"], phi, time.time(), uniform)
    for e in ("👍", "👎"):
        await sent.add_reaction(e)


@bot.tree.command(name="addquote", description="Add a quote to the pool")
@app_commands.describe(text="The quote", author="Who said it")
async def addquote(inter: discord.Interaction, text: str, author: str = ""):
    text = text.strip().strip("“”\"")
    if not text:
        await inter.response.send_message("Empty quote.", ephemeral=True)
        return
    await inter.response.defer(ephemeral=True)
    vec = (await asyncio.to_thread(embed, [text]))[0]
    qid = store.add_quote(text, author.strip(), vec)
    await inter.followup.send("Added." if qid else "Already in the pool.", ephemeral=True)


@bot.tree.command(name="rlstats", description="Average reward: learned policy vs uniform random")
async def rlstats(inter: discord.Interaction):
    rows = store.stats()
    if not rows:
        await inter.response.send_message("No finished draws yet.", ephemeral=True)
        return
    lines = [
        f"{'uniform random' if r['uniform'] else 'learned policy'}: n={r['n']}, mean reward={r['mean']:.3f}"
        for r in rows
    ]
    lines.append(f"model updates so far: {bandit.n}")
    await inter.response.send_message("\n".join(lines), ephemeral=True)


# ------------------------------------------------------------------ feedback
@bot.event
async def on_raw_reaction_add(p: discord.RawReactionActionEvent):
    if p.user_id == bot.user.id:
        return
    store.bump(p.message_id, txt=weight(p.emoji))


@bot.event
async def on_raw_reaction_remove(p: discord.RawReactionActionEvent):
    if p.user_id == bot.user.id:
        return
    store.bump(p.message_id, txt=-weight(p.emoji))


@bot.event
async def on_message(m: discord.Message):
    if m.author.bot or not m.content:
        return
    if QUOTES_CHANNEL and getattr(m.channel, "name", None) == QUOTES_CHANNEL:
        if not m.reference:                      # replies in #quotes are chat, not quotes
            for line in m.content.splitlines():
                r = parse_line(line)
                if r:
                    vec = (await asyncio.to_thread(embed, [r[0]]))[0]
                    if store.add_quote(r[0], r[1], vec):
                        logging.info("new quote from #%s: %s", QUOTES_CHANNEL, r[0][:60])
        return
    tr = text_reward(m.content)
    if tr == 0.0:
        return
    row = None
    if m.reference and m.reference.message_id:
        row = store.get_open(m.reference.message_id)
    if row is None:
        row = store.latest_open(m.channel.id, time.time() - FEEDBACK_SECS)
    if row is not None:
        store.bump(row["msg_id"], txt=tr)


@tasks.loop(seconds=60)
async def finalize():
    for row in store.due(time.time() - WINDOW):
        r = float(np.clip(row["txt"], -CLIP, CLIP))
        bandit.update(np.frombuffer(row["phi"], dtype=np.float32), r)
        store.finish(row["msg_id"], r)
        logging.info("finalized msg %s reward %.1f", row["msg_id"], r)
    bandit.save()


@bot.event
async def on_ready():
    logging.info("logged in as %s; %d emoji weights loaded", bot.user, len(WEIGHTS))


bot.run(TOKEN)
