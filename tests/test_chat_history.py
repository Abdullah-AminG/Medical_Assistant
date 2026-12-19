import sqlite3
import tempfile
import unittest
from pathlib import Path
from datetime import datetime
from chat_history import ChatHistory, automatic_title, placeholder, date_group

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'history.sqlite'
        self.history=ChatHistory(self.path)
    def tearDown(self): self.tmp.cleanup()
    def test_title(self):
        self.assertEqual(automatic_title('Mujhe sar mein dard hai'),'Sar mein dard hai')
        self.assertEqual(automatic_title('I have a fever'),'A fever')
        self.assertEqual(automatic_title('Hello!'),'New chat')
    def test_first_real_topic(self):
        self.history.record('a','Hello')
        self.history.record('a','Headache and nausea')
        self.history.record('a','25')
        self.assertEqual(self.history.list()[0][1],'Headache and nausea')
    def test_rename_and_search(self):
        self.history.record('a','Headache')
        self.history.rename('a','My example')
        self.history.record('a','Fever')
        self.assertEqual(self.history.list('EXAMPLE')[0][1],'My example')
        self.assertFalse(self.history.list('Fever'))
    def test_legacy_recovery(self):
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO chats(id,title) VALUES ('old','Conversation 8c12a461')")
        self.history.recover_title('old',['Hello','Fever and fatigue'])
        self.assertEqual(self.history.list()[0][1],'Fever and fatigue')
    def test_delete_metadata(self):
        self.history.record('a','Fever')
        self.history.remove('a')
        self.assertEqual(self.history.list(),[])
    def test_persistence(self):
        self.history.record('a','Fever')
        self.assertEqual(ChatHistory(self.path).list()[0][1],'Fever')
    def test_group_and_placeholder(self):
        self.assertTrue(placeholder('Chat · 8c12a461'))
        self.assertEqual(date_group(None),'Older')
