"""Local chat metadata, independent of the checkpoint and model APIs."""
import os
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent / 'runtime'


def clean_title(text):
    text = ' '.join(str(text).split())
    return text[:64].rstrip() or 'New chat'


def automatic_title(text):
    text = clean_title(text)
    text = re.sub(r'^(?:hi|hello|hey|salam|assalamualaikum|assalam o alaikum|السلام علیکم)[!, .]*$', '', text, flags=re.I)
    if not text:
        return 'New chat'
    text = re.sub(r'^(?:i have|i am experiencing|i feel|mujhe|mujay|mjy|mere|mera|مجھے)\s+', '', text, flags=re.I)
    words = text.split()
    title = ' '.join(words[:7]).strip(' .?!,')
    return clean_title(title[:1].upper() + title[1:])


def placeholder(title):
    return title == 'New chat' or bool(re.fullmatch(r'(?:Chat\s*·\s*|Conversation\s+|Case\s+)[0-9a-f]{8}', title, re.I))


class ChatHistory:
    def __init__(self, path=ROOT/'chats.sqlite'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)')
            cols = {r[1] for r in db.execute('PRAGMA table_info(chats)')}
            if 'updated' not in cols:
                db.execute('ALTER TABLE chats ADD COLUMN updated TEXT')
            if 'manual' not in cols:
                db.execute('ALTER TABLE chats ADD COLUMN manual INTEGER DEFAULT 0')
            db.execute('UPDATE chats SET updated=created WHERE updated IS NULL')

    def connect(self):
        return sqlite3.connect(self.path, timeout=15)

    def list(self, search=''):
        with self.connect() as db:
            rows = db.execute('SELECT id,title,updated FROM chats ORDER BY updated DESC, rowid DESC').fetchall()
        return [r for r in rows if search.casefold() in r[1].casefold()]

    def record(self, thread, message):
        title = automatic_title(message)
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO chats(id,title,updated) VALUES (?,?,CURRENT_TIMESTAMP)', (thread,title))
            row = db.execute('SELECT title,manual FROM chats WHERE id=?',(thread,)).fetchone()
            if not row[1] and placeholder(row[0]) and title != 'New chat':
                db.execute('UPDATE chats SET title=? WHERE id=?',(title,thread))
            db.execute('UPDATE chats SET updated=CURRENT_TIMESTAMP WHERE id=?',(thread,))

    def rename(self, thread, title):
        if not str(title).strip():
            raise ValueError('Enter a chat title.')
        with self.connect() as db:
            db.execute('UPDATE chats SET title=?,manual=1 WHERE id=?',(clean_title(title),thread))

    def recover_title(self, thread, messages):
        with self.connect() as db:
            row = db.execute('SELECT title,manual FROM chats WHERE id=?',(thread,)).fetchone()
            if not row or row[1] or not placeholder(row[0]): return
            for message in messages:
                title = automatic_title(message)
                if title != 'New chat':
                    db.execute('UPDATE chats SET title=? WHERE id=?',(title,thread))
                    break

    def remove(self, thread):
        with self.connect() as db:
            db.execute('DELETE FROM chats WHERE id=?',(thread,))


def date_group(stamp, today=None):
    try:
        date = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).astimezone().date()
        days = ((today or datetime.now().date()) - date).days
    except (ValueError, TypeError):
        return 'Older'
    return 'Today' if days <= 0 else 'Yesterday' if days == 1 else 'Previous 7 days' if days <= 7 else 'Older'
