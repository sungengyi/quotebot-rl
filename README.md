# RL quote bot (contextual bandit)

`/rlquote` reads the last ~10 human messages in the channel it is used in, embeds them, and picks a
quote with linear Thompson sampling. Reward (after 30 min) = 👍 count − 👎 count +
"good one / lol" style replies, clipped to [-2, 2]. The model updates online.
10% of draws are uniformly random: they keep exploring and give a baseline (`/rlstats`).

## Setup (Windows, PowerShell)
```
cd ~\quotebot-rl
python -m venv venv
venv\Scripts\activate #windows
source venv/bin/activate #linux
pip install -r requirements.txt
copy .env.example .env      # then paste your bot token into .env
```
Developer Portal: Bot -> enable **Message Content Intent**. Invite with scopes
`bot` + `applications.commands` and permissions View Channel, Send Messages,
Read Message History, Add Reactions, Use Slash Commands.

## Warm start (optional but recommended, bot.py stopped)
```
python bootstrap.py --quotes-channel quotes --scan
python bootstrap.py --file quotes.txt     # extra quotes, one per line: text | author
```
`--quotes-channel` imports every message in #quotes as a quote. `--channel` reads the old
Quote Bot's draws in #quote (also added to the pool), and
trains the model on how those draws were received.

## Run
```
python bot.py
```
Commands: `/rlquote`, `/addquote`, `/rlstats`.
Files created: `quotes.db` (quotes + draws), `bandit.npz` (learned model). Back them up.
