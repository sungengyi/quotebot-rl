"""SQLite storage for quotes and in-flight (not yet rewarded) draws."""
import sqlite3

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS quotes(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  author TEXT NOT NULL DEFAULT '',
  key TEXT NOT NULL UNIQUE,
  emb BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS pending(
  msg_id INTEGER PRIMARY KEY,
  channel_id INTEGER NOT NULL,
  qid INTEGER NOT NULL,
  phi BLOB NOT NULL,
  t0 REAL NOT NULL,
  up INTEGER NOT NULL DEFAULT 0,
  down INTEGER NOT NULL DEFAULT 0,
  txt REAL NOT NULL DEFAULT 0,
  uniform INTEGER NOT NULL DEFAULT 0,
  done INTEGER NOT NULL DEFAULT 0,
  reward REAL
);
"""


def norm_key(text):
    return " ".join(text.lower().split())


class Store:
    def __init__(self, path="quotes.db"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---- quotes ----
    def add_quote(self, text, author, emb):
        """Returns new id, or None if the quote already exists."""
        try:
            cur = self.db.execute(
                "INSERT INTO quotes(text, author, key, emb) VALUES (?,?,?,?)",
                (text, author, norm_key(text), np.asarray(emb, dtype=np.float32).tobytes()),
            )
            self.db.commit()
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None

    def has_quote(self, text):
        return self.db.execute(
            "SELECT 1 FROM quotes WHERE key=?", (norm_key(text),)
        ).fetchone() is not None

    def load_quotes(self):
        rows = self.db.execute("SELECT id, text, author, emb FROM quotes ORDER BY id").fetchall()
        if not rows:
            return [], np.zeros((0, 384), dtype=np.float32)
        Q = np.stack([np.frombuffer(r["emb"], dtype=np.float32) for r in rows])
        return rows, Q

    # ---- pending draws ----
    def add_pending(self, msg_id, channel_id, qid, phi, t0, uniform):
        self.db.execute(
            "INSERT OR REPLACE INTO pending(msg_id, channel_id, qid, phi, t0, uniform) "
            "VALUES (?,?,?,?,?,?)",
            (msg_id, channel_id, qid, np.asarray(phi, dtype=np.float32).tobytes(), t0, uniform),
        )
        self.db.commit()

    def get_open(self, msg_id):
        return self.db.execute(
            "SELECT * FROM pending WHERE msg_id=? AND done=0", (msg_id,)
        ).fetchone()

    def bump(self, msg_id, up=0, down=0, txt=0.0):
        self.db.execute(
            "UPDATE pending SET up=MAX(0, up+?), down=MAX(0, down+?), txt=txt+? "
            "WHERE msg_id=? AND done=0",
            (up, down, txt, msg_id),
        )
        self.db.commit()

    def latest_open(self, channel_id, since):
        return self.db.execute(
            "SELECT * FROM pending WHERE channel_id=? AND done=0 AND t0>=? "
            "ORDER BY t0 DESC LIMIT 1",
            (channel_id, since),
        ).fetchone()

    def recent_qids(self, channel_id, n):
        rows = self.db.execute(
            "SELECT qid FROM pending WHERE channel_id=? ORDER BY t0 DESC LIMIT ?",
            (channel_id, n),
        ).fetchall()
        return [r["qid"] for r in rows]

    def due(self, cutoff):
        return self.db.execute(
            "SELECT * FROM pending WHERE done=0 AND t0<=?", (cutoff,)
        ).fetchall()

    def finish(self, msg_id, reward):
        self.db.execute(
            "UPDATE pending SET done=1, reward=? WHERE msg_id=?", (reward, msg_id)
        )
        self.db.commit()

    def stats(self):
        return self.db.execute(
            "SELECT uniform, COUNT(*) n, AVG(reward) mean FROM pending "
            "WHERE done=1 GROUP BY uniform"
        ).fetchall()
