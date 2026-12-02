from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates, offline_answer

@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0

class BaselineAgent:
    """Deterministic offline control: only the current user's current thread."""
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline((user_id, thread_id), message)

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for key, s in self.sessions.items() if key[1] == thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for key, s in self.sessions.items() if key[1] == thread_id)

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({'role': 'user', 'content': message})
        prompt_tokens = sum(estimate_tokens(m['content']) for m in state.messages)
        facts = {}
        for item in state.messages:
            if item['role'] == 'user':
                facts.update(extract_profile_updates(item['content']))
        answer = offline_answer(message, facts)
        state.messages.append({'role': 'assistant', 'content': answer})
        state.token_usage += estimate_tokens(message) + estimate_tokens(answer)
        state.prompt_tokens_processed += prompt_tokens
        return {'response': answer, 'prompt_tokens': prompt_tokens, 'mode': 'offline'}

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError('Optional live mode is not implemented')
