"""Warm-start from channel history (and optionally a text file of quotes).

Usage:
  python bootstrap.py --channel quote --limit 5000 --bot-name "Quote Bot"
  python bootstrap.py --quotes-channel quotes --channel quote
  python bootstrap.py --file quotes.txt          # one quote per line: text | author
Run it while bot.py is stopped.
"""
import argparse
import asyncio
import os
import re
from collections import deque

import discord
import numpy as np
from dotenv import load_dotenv

from bandit import Bandit, embed, features, text_reward
from store import Store

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("--channel", default=None,
                help="chat channel to scan for old-bot draws (default: all text channels)")
ap.add_argument("--limit", type=int, default=5000)
ap.add_argument("--bot-name", default="",
                help="optional: only count draws from bots whose name contains this")
ap.add_argument("--file", default=None)
ap.add_argument("--reset", action="store_true",
                help="discard the learned model (bandit.npz) before training")
ap.add_argument("--scan", action="store_true",
                help="with --quotes-channel: also scan chat channels for old-bot draws")
ap.add_argument("--quotes-channel", default=None,
                help="channel whose messages ARE the quotes (e.g. quotes)")
args = ap.parse_args()

if args.reset and os.path.exists("bandit.npz"):
    os.remove("bandit.npz")
store = Store("quotes.db")
bandit = Bandit("bandit.npz")

QUOTE_RE = re.compile(
    r'^\s*[“"”„«]+\s*(.+?)\s*[”"“»]+\s*[-–—―]+\s*(.+?)\s*$', re.S)
LOOSE_RE = re.compile(r"^(.+?)\s+(?:--|—|–)\s*(.{1,40})$")


def clean(s):
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"<[@#!&]+\d+>", "", s)
    return " ".join(s.split())


def parse_line(line):
    """“quote” --Name  (any quote marks, -, --, —). None if it isn't a quote."""
    m = QUOTE_RE.match(line.strip()) or LOOSE_RE.match(line.strip())
    if not m:
        return None
    text, author = m.group(1).strip(), m.group(2).strip()
    return (text, author) if text and author else None


def parse_quote(desc):
    """For the old bot's embeds: fall back to the whole text with no author."""
    desc = (desc or "").strip()
    return parse_line(desc) or (desc.strip("“”\" "), "")


def reaction_reward(msg):
    up = down = 0
    for r in msg.reactions:
        e = str(r.emoji).replace("\ufe0f", "")
        if e in {"👍", "😂", "🤣", "❤", "🔥", "💯", "👏", "😆"}:
            up += r.count
        elif e == "👎":
            down += r.count
    return up - down


def import_file(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text, _, author = line.partition("|")
            items.append((text.strip().strip("“”\""), author.strip()))
    vecs = embed([t for t, _ in items]) if items else []
    added = sum(store.add_quote(t, a, v) is not None for (t, a), v in zip(items, vecs))
    print(f"imported {added} new quotes from {path}")


class Boot(discord.Client):
    async def on_ready(self):
        try:
            await self.run_history()
        finally:
            await self.close()

    async def import_quotes_channel(self):
        qc = discord.utils.get(self.get_all_channels(), name=args.quotes_channel)
        if qc is None:
            print(f"channel #{args.quotes_channel} not found")
            return
        items, skipped = [], []
        async for m in qc.history(limit=None, oldest_first=True):
            if m.author.id == self.user.id or m.reference:   # skip ourselves and replies
                continue
            for line in m.content.splitlines():
                if not line.strip():
                    continue
                r = parse_line(line)
                if r:
                    items.append(r)
                else:
                    skipped.append(line.strip())
        vecs = embed([t for t, _ in items]) if items else []
        added = sum(store.add_quote(t, a, v) is not None for (t, a), v in zip(items, vecs))
        print(f"#{args.quotes_channel}: parsed {len(items)} quotes, added {added} new, "
              f"skipped {len(skipped)} lines that don't look like quotes")
        for line in skipped[:8]:
            print("   skipped:", line[:80])

    async def run_history(self):
        if args.quotes_channel:
            await self.import_quotes_channel()
        if args.quotes_channel and not args.scan:
            return
        if args.channel:
            chans = [c for c in self.get_all_channels() if c.name == args.channel]
        else:
            chans = [c for c in self.get_all_channels()
                     if isinstance(c, discord.TextChannel) and c.name != args.quotes_channel]
        events = []                  # dicts: ctx, text, author, reward, t
        for chan in chans:
            buf = deque(maxlen=10)   # recent human messages in this channel, newest last
            n0 = len(events)
            try:
                async for m in chan.history(limit=args.limit, oldest_first=True):
                    if m.author.bot:
                        if ((not args.bot_name or args.bot_name.lower() in m.author.name.lower())
                                and m.author.id != self.user.id and m.embeds):
                            text, author = parse_quote(m.embeds[0].description)
                            if text:
                                events.append(dict(
                                    ctx="\n".join(reversed(buf)), text=text, author=author,
                                    reward=float(reaction_reward(m)), t=m.created_at))
                        continue
                    c = clean(m.content)
                    if not c:
                        continue
                    tr = text_reward(c)
                    if tr and len(events) > n0 and (m.created_at - events[-1]["t"]).total_seconds() < 180:
                        events[-1]["reward"] += tr
                    buf.append(c)
            except discord.Forbidden:
                continue             # no permission to read this channel
            if len(events) > n0:
                print(f"#{chan.name}: {len(events) - n0} draws")
        print(f"found {len(events)} past quote draws")
        if not events:
            return
        ctx_vecs = embed([e["ctx"][:1500] or "hello" for e in events])
        q_vecs = embed([e["text"] for e in events])
        for e, cv, qv in zip(events, ctx_vecs, q_vecs):
            store.add_quote(e["text"], e["author"], qv)
            x = features(cv, qv[None, :])[0]
            bandit.update(x, float(np.clip(e["reward"], -2, 2)))
        bandit.save()
        rewards = np.array([e["reward"] for e in events])
        print(f"updated model on {len(events)} draws; mean reward {rewards.mean():.2f}")


if args.file:
    import_file(args.file)
if args.scan or args.channel or args.quotes_channel:
    intents = discord.Intents.default()
    intents.message_content = True
    Boot(intents=intents).run(os.environ["DISCORD_TOKEN"])
