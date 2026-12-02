from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import unicodedata
import pytest
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, CompactMemoryManager, extract_profile_updates, estimate_tokens
from benchmark import load_conversations, run_agent_benchmark


def make_config(tmp_path: Path):
    return replace(load_config(), state_dir=tmp_path / 'state', live_mode=False,
                   compact_threshold_tokens=120, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / 'profiles')
    assert store.read_text('user') == ''
    path = store.write_text('user', 'Hải Phòng và Hải Phòng')
    assert path.name == 'User.md'
    assert store.edit_text('user', 'Hải Phòng', 'Vinh')
    assert store.read_text('user') == 'Vinh và Hải Phòng'
    assert not store.edit_text('user', 'absent', 'x')
    assert store.file_size('user') == len('Vinh và Hải Phòng'.encode('utf-8'))
    assert UserProfileStore(store.root_dir).read_text('user') == 'Vinh và Hải Phòng'
    for uid in ['User', '../../escape', 'a/b', 'a_b']:
        store.write_text(uid, uid)
        assert store.path_for(uid).resolve().is_relative_to(store.root_dir.resolve())
    assert len({store.path_for(uid) for uid in ['user', 'User', '../../escape', 'a/b', 'a_b']}) == 5


def test_compact_trigger(tmp_path: Path) -> None:
    memory = CompactMemoryManager(120, 2)
    memory.append('long', 'user', 'Tôi tên là Ánh Mai. Tôi sống ở Vinh.')
    messages = [('Bối cảnh kiểm thử hệ thống dữ liệu. ' * 30) + str(i) for i in range(12)]
    for message in messages:
        memory.append('long', 'user', message)
    ctx = memory.context('long')
    assert ctx['messages'] == [{'role': 'user', 'content': m} for m in messages[-2:]]
    assert json.loads(ctx['summary'])['facts']['name'] == 'Ánh Mai'
    assert ctx['compactions'] > 1
    assert estimate_tokens(ctx['summary']) < sum(estimate_tokens(m) for m in messages[:-2])
    assert memory.context('other')['messages'] == []
    assert memory.compaction_count('other') == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline, advanced = BaselineAgent(config, True), AdvancedAgent(config, True)
    for agent in [baseline, advanced]:
        agent.reply('a', 'old', 'Tôi tên là Ánh Mai. Tôi đang sống ở Vinh.')
        assert 'Ánh Mai' in agent.reply('a', 'old', 'Tên mình là gì?')['response']
    restarted = AdvancedAgent(config, True)
    assert 'Ánh Mai' in restarted.reply('a', 'new', 'Tên mình là gì?')['response']
    assert 'Ánh Mai' not in baseline.reply('a', 'new', 'Tên mình là gì?')['response']
    assert baseline.memory_file_size('a') == 0
    assert 'Ánh Mai' not in restarted.reply('b', 'new', 'Tên mình là gì?')['response']


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline, advanced = BaselineAgent(config, True), AdvancedAgent(config, True)
    messages = ['Tôi tên là Ánh Mai.'] + [('Thảo luận về xử lý dữ liệu và hàng đợi. ' * 25) + str(i) for i in range(30)]
    for message in messages:
        baseline.reply('a', 'long', message)
        advanced.reply('a', 'long', message)
    assert advanced.compaction_count('long') > 0
    assert 0 < advanced.prompt_token_usage('long') < baseline.prompt_token_usage('long')
    assert 'Ánh Mai' in advanced.reply('a', 'long', 'Tên mình là gì?')['response']


@pytest.mark.parametrize('message', ['Nhắc lại tên và nơi ở của mình.', 'Nhắc lại giúp mình tên và style trả lời mình thích.', 'Mình đang ở Vinh phải không?', 'Nhắc lại giúp mình: tên, món ăn yêu thích và mình nuôi con gì.'])
def test_recall_request_does_not_become_fact(message):
    assert extract_profile_updates(message) == {}


def test_correction_and_noise_with_new_entities(tmp_path):
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, True)
    agent.reply('a', 'same', 'Tôi tên là Ánh Mai. Tôi sống ở Hải Phòng. Tôi làm data engineer.')
    agent.reply('a', 'same', 'Tôi không còn ở Hải Phòng, giờ tôi chuyển sang sống ở Vinh.')
    agent.reply('a', 'same', 'Tokyo chỉ là nơi đi họp, tôi không sống ở đó.')
    agent.reply('a', 'same', 'Designer chỉ là câu đùa, nghề của mình vẫn là data engineer.')
    agent.reply('b', 'same', 'Tôi tên là Bình. Tôi ở Seoul.')
    answer = agent.reply('a', 'same', 'Tên mình, nơi ở và nghề nghiệp là gì?')['response']
    assert all(value in answer for value in ['Ánh Mai', 'Vinh', 'data engineer'])
    assert all(value not in answer for value in ['Hải Phòng', 'Tokyo', 'Designer', 'Bình', 'Seoul'])
    assert 'Hải Phòng' not in agent.profile_store.read_text('a')


def test_unicode_and_prompt_accounting(tmp_path):
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, True)
    agent.reply('a', 'old', unicodedata.normalize('NFD', 'Tôi tên là Ánh Mai.'))
    fresh = AdvancedAgent(config, True)
    message = 'Tên mình là gì?'
    result = fresh.reply('a', 'new', message)
    assert 'Ánh Mai' in result['response']
    assert result['prompt_tokens'] == estimate_tokens(fresh.profile_store.read_text('a')) + estimate_tokens(message)
    assert fresh.token_usage('new') == estimate_tokens(message) + estimate_tokens(result['response'])


def test_benchmark_repeats_with_clean_state(tmp_path):
    config = make_config(tmp_path)
    conversations = load_conversations(config.data_dir / 'advanced_long_context.json')
    rows = []
    for i in range(2):
        isolated = replace(config, state_dir=tmp_path / str(i))
        rows.append(run_agent_benchmark('Advanced', AdvancedAgent(isolated, True), conversations, isolated))
    assert rows[0] == rows[1]
    assert rows[0].recall_score == 1
    assert rows[0].compactions > 0
