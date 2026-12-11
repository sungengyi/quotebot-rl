"""Crawl the server's message history and tally every reaction emoji.

Usage:
  python crawl_reactions.py                    # all readable text channels, full history
  python crawl_reactions.py --limit 5000       # last 5000 messages per channel
  python crawl_reactions.py --channel general  # one channel
  python crawl_reactions.py --bot-draws        # only reactions on bot embeds (Quote Bot draws)

Writes:
  reactions_report.csv   emoji, kind, description, reactions, messages, channels
  emoji_weights.json     {"catee": 0.5, "😹": 0.5, ...}  <- edit the values, e.g. catee: -0.25
Custom emoji are keyed by name (e.g. "catee"); unicode emoji by the character itself.
"""
import argparse
import csv
import json
import os
import unicodedata
from collections import defaultdict

import discord
from dotenv import load_dotenv

try:                                     # optional: pip install emoji  -> shows :joy_cat: style names
    import emoji as emoji_lib
except ImportError:
    emoji_lib = None

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("--channel", default=None, help="only this channel name")
ap.add_argument("--limit", type=int, default=None, help="messages per channel (default: all)")
ap.add_argument("--bot-draws", action="store_true", help="only count reactions on bot embed messages")
ap.add_argument("--default-weight", type=float, default=0.5, help="value pre-filled in emoji_weights.json")
args = ap.parse_args()


def classify(e):
    """-> (key, kind, description) for a reaction emoji (str, Emoji or PartialEmoji)."""
    if isinstance(e, str):
        name, cid = e, None
    else:
        name, cid = e.name, getattr(e, "id", None)
    if cid:                                           # custom server emoji
        return name, "custom", f"id={cid}" + (" (animated)" if getattr(e, "animated", False) else "")
    key = name.replace("️", "")
    if emoji_lib:
        desc = emoji_lib.demojize(key)
    else:
        try:
            desc = unicodedata.name(key[0]).lower()
        except (ValueError, IndexError):
            desc = ""
    return key, "unicode", desc


class Crawler(discord.Client):
    async def on_ready(self):
        try:
            await self.crawl()
        finally:
            await self.close()

    async def crawl(self):
        stats = defaultdict(lambda: dict(reactions=0, messages=0, channels=set(), kind="", desc=""))
        chans = [c for c in self.get_all_channels()
                 if isinstance(c, discord.TextChannel) and (not args.channel or c.name == args.channel)]
        total_msgs = 0
        for ch in chans:
            n = 0
            try:
                async for m in ch.history(limit=args.limit):
                    n += 1
                    if args.bot_draws and not (m.author.bot and m.embeds):
                        continue
                    for r in m.reactions:
                        key, kind, desc = classify(r.emoji)
                        s = stats[key]
                        s["reactions"] += r.count
                        s["messages"] += 1
                        s["channels"].add(ch.name)
                        s["kind"], s["desc"] = kind, desc
            except discord.Forbidden:
                print(f"#{ch.name}: no access, skipped")
                continue
            total_msgs += n
            print(f"#{ch.name}: {n} messages")
        rows = sorted(stats.items(), key=lambda kv: -kv[1]["reactions"])
        print(f"\n{total_msgs} messages scanned, {len(rows)} distinct emoji\n")
        print(f"{'emoji':<22}{'kind':<9}{'reactions':>10}{'messages':>10}  description")
        for key, s in rows:
            print(f"{key:<22}{s['kind']:<9}{s['reactions']:>10}{s['messages']:>10}  {s['desc']}")
        with open("reactions_report.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["emoji", "kind", "description", "reactions", "messages", "channels"])
            for key, s in rows:
                w.writerow([key, s["kind"], s["desc"], s["reactions"], s["messages"],
                            ";".join(sorted(s["channels"]))])
        weights = {key: args.default_weight for key, _ in rows}
        if os.path.exists("emoji_weights.json"):      # never clobber hand-edited weights
            old = json.load(open("emoji_weights.json", encoding="utf-8"))
            weights = {k: old.get(k, v) for k, v in weights.items()}
        with open("emoji_weights.json", "w", encoding="utf-8") as f:
            json.dump(weights, f, ensure_ascii=False, indent=2)
        print("\nwrote reactions_report.csv and emoji_weights.json")


intents = discord.Intents.default()
Crawler(intents=intents).run(os.environ["DISCORD_TOKEN"])
