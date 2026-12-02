from __future__ import annotations
from dataclasses import dataclass
import json
from typing import Any
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates, offline_answer

@dataclass
class AgentContext:
    user_id: str
    memory_path: str

class AdvancedAgent:
    """Recent messages + per-thread compact summary + persistent user profile."""
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / 'profiles')
        self.compact_memory = CompactMemoryManager(self.config.compact_threshold_tokens, self.config.compact_keep_messages)
        self.thread_tokens = {}
        self.thread_prompt_tokens = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Internal tuple keys prevent cross-user leakage with identical thread IDs.
        return self._reply_offline(user_id, (user_id, thread_id), message)

    def token_usage(self, thread_id: str) -> int:
        return sum(n for key, n in self.thread_tokens.items() if key[1] == thread_id)

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(n for key, n in self.thread_prompt_tokens.items() if key[1] == thread_id)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(ctx['compactions'] for key, ctx in self.compact_memory.state.items() if key[1] == thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        self.profile_store.update_facts(user_id, updates)
        self.compact_memory.append(thread_id, 'user', message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        answer = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, 'assistant', answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(answer)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {'response': answer, 'prompt_tokens': prompt_tokens, 'mode': 'offline'}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(thread_id)
        return (estimate_tokens(self.profile_store.read_text(user_id)) + estimate_tokens(ctx['summary'])
                + sum(estimate_tokens(m['content']) for m in ctx['messages']))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        ctx = self.compact_memory.context(thread_id)
        facts = {}
        if ctx['summary']:
            facts.update(json.loads(ctx['summary']).get('facts', {}))
        for item in ctx['messages']:
            if item['role'] == 'user':
                facts.update(extract_profile_updates(item['content']))
        # Persisted corrections override any stale values in the thread summary.
        facts.update(self.profile_store.facts(user_id))
        return offline_answer(message, facts)

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError('Optional live mode is not implemented')
