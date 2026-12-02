from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import json
import tempfile
import unicodedata
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config

@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int

def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding='utf-8'))

def recall_points(answer: str, expected: list[str]) -> float:
    normalize = lambda s: unicodedata.normalize('NFC', s).casefold()
    if not expected:
        return 0.0
    hits = sum(normalize(value) in normalize(answer) for value in expected)
    return 1.0 if hits == len(expected) else 0.5 if hits else 0.0

def heuristic_quality(answer: str, expected: list[str]) -> float:
    """4 * recall + 0.5 nonempty + 0.5 concise (<=500 characters)."""
    return 4 * recall_points(answer, expected) + 0.5 * bool(answer.strip()) + 0.5 * bool(answer.strip() and len(answer) <= 500)

def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {c['user_id'] for c in conversations}
    before = sum(agent.memory_file_size(user) for user in users)
    threads, recall, quality = [], [], []
    for index, conversation in enumerate(conversations):
        user = conversation['user_id']
        thread = f'train-{index}'
        threads.append(thread)
        for message in conversation['turns']:
            agent.reply(user, thread, message)
        for qindex, question in enumerate(conversation['recall_questions']):
            thread = f'recall-{index}-{qindex}'
            threads.append(thread)
            answer = agent.reply(user, thread, question['question'])['response']
            recall.append(recall_points(answer, question['expected_contains']))
            quality.append(heuristic_quality(answer, question['expected_contains']))
    return BenchmarkRow(agent_name, sum(agent.token_usage(t) for t in threads),
                        sum(agent.prompt_token_usage(t) for t in threads),
                        sum(recall) / len(recall) if recall else 0.0,
                        sum(quality) / len(quality) if quality else 0.0,
                        sum(agent.memory_file_size(u) for u in users) - before,
                        sum(agent.compaction_count(t) for t in threads))

def format_rows(rows: list[BenchmarkRow]) -> str:
    labels = ['Agent', 'Agent tokens only', 'Prompt tokens processed', 'Cross-session recall', 'Response quality', 'Memory growth (bytes)', 'Compactions']
    lines = ['| ' + ' | '.join(labels) + ' |', '| ' + ' | '.join(['---'] * len(labels)) + ' |']
    for r in rows:
        values = [r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed, f'{r.recall_score:.3f}', f'{r.response_quality:.3f}', r.memory_growth_bytes, r.compactions]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    return '\n'.join(lines)

def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    for title, filename in [('Standard benchmark', 'conversations.json'), ('Long-context stress benchmark', 'advanced_long_context.json')]:
        conversations = load_conversations(config.data_dir / filename)
        with tempfile.TemporaryDirectory(prefix='memory-lab-') as directory:
            isolated = replace(config, state_dir=Path(directory), live_mode=False)
            rows = [run_agent_benchmark(name, cls(isolated, force_offline=True), conversations, isolated)
                    for name, cls in [('Baseline', BaselineAgent), ('Advanced', AdvancedAgent)]]
            print(title)
            print(format_rows(rows))
            print()

if __name__ == '__main__':
    main()
