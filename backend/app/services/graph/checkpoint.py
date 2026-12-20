"""Checkpointing keyed by session_id (LangGraph `thread_id`).

Kept deliberately simple: an in-memory saver shared by the app, limited to the most recent sessions. A run always
starts from a FULL fresh state after the session's old checkpoints are cleared, so nothing from an earlier question
can leak into the next one. Checkpoints exist so a failed run's partial progress can be inspected
(`graph.get_state(config)`); the durable record of every run is the `research_runs` collection in MongoDB.
"""
import threading
from collections import OrderedDict

from langgraph.checkpoint.memory import InMemorySaver


class ResearchCheckpoints:
    def __init__(self, max_sessions: int = 200):
        self.saver = InMemorySaver()
        self.max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def begin(self, session_id: str) -> dict:
        """Forget this session's previous checkpoints, register it as most recent, return the run config."""
        with self._lock:
            self.saver.delete_thread(session_id)
            self._sessions.pop(session_id, None)
            self._sessions[session_id] = None
            while len(self._sessions) > self.max_sessions:
                old, _ = self._sessions.popitem(last=False)
                self.saver.delete_thread(old)
        return self.config(session_id)

    @staticmethod
    def config(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self.saver.delete_thread(session_id)

    def __len__(self) -> int:
        return len(self._sessions)
