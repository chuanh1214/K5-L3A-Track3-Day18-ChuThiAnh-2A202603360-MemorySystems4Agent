from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import re
from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {'name': 'Tên', 'location': 'Nơi ở hiện tại', 'profession': 'Nghề nghiệp hiện tại', 'response_style': 'Style trả lời mong muốn', 'interests': 'Mối quan tâm kỹ thuật', 'favorite_drink': 'Đồ uống yêu thích', 'favorite_food': 'Món ăn yêu thích', 'pet': 'Thú cưng'}

def estimate_tokens(text: str) -> int:
    """Deterministic character estimate shared by both agents, not billing tokens."""
    return (len(text.strip()) + 3) // 4

@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('A nonempty user ID is required')
        # Exact-ID hashes avoid case and punctuation aliases on Windows.
        directory = hashlib.sha256(user_id.encode('utf-8')).hexdigest()
        root = Path(self.root_dir).resolve()
        path = root / directory / 'User.md'
        if not path.resolve().is_relative_to(root):
            raise ValueError('Profile path escapes root')
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding='utf-8') if path.exists() else ''

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_facts(self.read_text(user_id))

    def update_facts(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        text = self.read_text(user_id)
        notes = [line for line in text.splitlines() if not re.match(r'^- (?:' + '|'.join(PROFILE_FIELDS) + r'): ', line) and line != '# User profile']
        facts = self.facts(user_id)
        facts.update(updates)
        lines = ['# User profile', *notes]
        lines += [f'- {key}: {json.dumps(value, ensure_ascii=False)}' for key, value in facts.items()]
        self.write_text(user_id, '\n'.join(lines).rstrip() + '\n')

def parse_facts(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        match = re.match(r'^- (\w+): (.*)$', line)
        if match and match[1] in PROFILE_FIELDS:
            try:
                value = json.loads(match[2])
            except json.JSONDecodeError:
                continue
            if isinstance(value, str):
                facts[match[1]] = value
    return facts

def extract_profile_updates(message: str) -> dict[str, str]:
    """Conservative assertion grammar; process corrections in clause order."""
    result = {}
    subject = r'(?:mình|tôi|tớ|em)'
    patterns = {
        'name': rf'{subject}\s+tên\s+(?:là\s+)?(.+)',
        'location': rf'(?:{subject}\s+(?:(?:hiện tại|hiện|giờ|vẫn|đang|thực ra|từ tuần này)\s+)*|hiện\s+)(?:(?:chuyển sang|chuyển đến)\s+)?(?:sống ở|ở|làm việc ở)\s+(.+)',
        'profession': rf'(?:{subject}\s+(?:(?:vẫn|đang|hiện tại)\s+)*làm|nghề(?: nghiệp)?(?: hiện tại| của mình)?\s+(?:thì\s+)?(?:vẫn\s+)?là|giờ\s+(?:mình\s+)?chuyển sang)\s+(.+)',
        'favorite_drink': r'(?:đồ uống yêu thích(?: của mình)?|thức uống yêu thích(?: của mình)?)\s+là\s+(.+)',
        'favorite_food': r'món ăn yêu thích(?: của mình)?\s+là\s+(.+)',
        'pet': rf'{subject}\s+nuôi\s+(.+)',
        'interests': rf'{subject}\s+(?:vẫn\s+)?(?:thích|đang quan tâm(?: nhiều)?(?: đến)?|quan tâm đến)\s+(.+)',
    }
    for sentence in split_sentences(message):
        low = sentence.casefold()
        if '?' in sentence or re.search(r'\b(?:nếu|giả sử|có thể|sẽ hỏi|đừng nói|đừng lấy|nhắc lại|nhớ lại|tóm tắt)\b', low):
            continue
        interest = re.search(patterns['interests'], sentence, re.I)
        if interest and re.search(r'\b(?:Python|AI|MLOps|RAG|Java|Rust|Go|SQL|C\+\+|kỹ thuật|lập trình|machine learning)\b', interest[1], re.I):
            result['interests'] = interest[1].rstrip(' .')
        for clause in re.split(r',|;|\bchứ\b|\bnhưng\b|\bvà\s+(?=(?:mình|đang làm|hiện ở))', sentence, flags=re.I):
            clause = clause.strip(' .!:;-')
            if re.match(r'đang làm\s+', clause, re.I):
                clause = 'Mình ' + clause
            lower = clause.casefold()
            if re.search(r'không (?:còn|sống|phải)|câu đùa|nơi.*họp|ví dụ cũ', lower):
                continue
            for key, pattern in patterns.items():
                if key == 'interests':
                    continue
                if key == 'location' and re.search(r'làm việc ở', clause, re.I) and not re.search(r'vài tháng|chuyển|từ tuần này', sentence, re.I):
                    continue
                match = re.search(pattern, clause, re.I)
                if not match:
                    continue
                value = re.split(r'\s+(?:chứ|dù|vì|để|cho|vài tháng|trong giai đoạn)\b', match[1], maxsplit=1, flags=re.I)[0].strip(' .!:;')
                if not value:
                    continue
                if key == 'interests' and re.search(r'trả lời|giải thích|markdown|cách ', value, re.I):
                    continue
                if key == 'profession' and re.match(r'việc\b', value, re.I):
                    continue
                result[key] = value
        if re.search(r'(?:muốn|thích|hãy).*trả lời|style trả lời.*(?:giữ|ngắn)|cách giải thích.*ngắn', low):
            if re.search(r'ngắn|gọn|bullet|chi tiết|dài|ví dụ', low):
                match = re.search(r'(?:trả lời|style trả lời|cách giải thích)\s+(.+)', sentence, re.I)
                if match:
                    result['response_style'] = re.sub(r'\bngắn\b(?!\s+gọn)', 'ngắn gọn', match[1].strip(' .'), flags=re.I)
    return result

def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Retain structured facts and bounded, deduplicated topic excerpts."""
    facts, topics = {}, []
    for message in messages:
        content = message['content']
        if message['role'] == 'summary':
            try:
                previous = json.loads(content)
                facts.update(previous.get('facts', {}))
                topics.extend(previous.get('topics', []))
            except (ValueError, AttributeError):
                topics.append(normalize_text(content)[:160])
        elif message['role'] == 'user':
            facts.update(extract_profile_updates(content))
            for sentence in split_sentences(content):
                excerpt = normalize_text(sentence)[:160]
                if excerpt and excerpt not in topics:
                    topics.append(excerpt)
    unique = list(dict.fromkeys(topics))
    count = max(0, max_items)
    topics = (unique[:count // 2] + unique[-(count - count // 2):]) if count else []
    return json.dumps({'facts': facts, 'topics': list(dict.fromkeys(topics))}, ensure_ascii=False)

@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self):
        if self.threshold_tokens <= 0 or self.keep_messages < 0:
            raise ValueError('Threshold must be positive and keep_messages nonnegative')

    def append(self, thread_id: str, role: str, content: str) -> None:
        ctx = self.context(thread_id)
        ctx['messages'].append({'role': role, 'content': content})
        messages = ctx['messages']
        size = estimate_tokens(ctx['summary']) + sum(estimate_tokens(m['content']) for m in messages)
        if size > self.threshold_tokens and len(messages) > self.keep_messages:
            split = len(messages) - self.keep_messages
            prior = [{'role': 'summary', 'content': ctx['summary']}] if ctx['summary'] else []
            ctx['summary'] = summarize_messages(prior + messages[:split])
            ctx['messages'] = messages[split:]
            ctx['compactions'] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {'messages': [], 'summary': '', 'compactions': 0})

    def compaction_count(self, thread_id: str) -> int:
        return self.context(thread_id)['compactions']

def offline_answer(message: str, facts: dict[str, str]) -> str:
    """Select fields requested by the user; never echo facts from the question."""
    low = normalize_text(message).casefold()
    cues = {
        'name': ('tên', 'là ai'), 'location': ('ở đâu', 'nơi ở', 'đang ở', 'sống', 'còn ở'),
        'profession': ('nghề', 'công việc', 'làm gì'),
        'response_style': ('style', 'kiểu trả lời', 'trả lời như', 'cách trả lời'),
        'favorite_drink': ('đồ uống', 'thức uống'), 'favorite_food': ('món ăn',),
        'pet': ('nuôi', 'thú cưng'), 'interests': ('quan tâm', 'sở thích', 'kỹ thuật chính'),
    }
    request = '?' in message or any(x in low for x in ('nhắc lại', 'tóm tắt', 'nhớ lại'))
    if not request:
        return 'Đã ghi nhận thông tin bạn vừa chia sẻ.'
    keys = [key for key, words in cues.items() if any(word in low for word in words)]
    if 'là ai' in low or 'tóm tắt' in low:
        keys = list(dict.fromkeys(keys + ['name', 'profession', 'interests']))
    values = [f'{PROFILE_FIELDS[key]}: {facts[key]}' for key in keys if key in facts]
    return '; '.join(values) + '.' if values else 'Mình chưa có thông tin này trong bộ nhớ hiện có.'
