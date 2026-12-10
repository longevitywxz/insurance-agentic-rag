"""Single-process JSON persistence. Readers never observe partial writes."""
import json
from threading import RLock
import uuid

_lock = RLock()


def write_json(path, value):
    with _lock:
        temporary = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        temporary.replace(path)


def append_json(path, item, limit):
    with _lock:
        rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
        rows.append(item)
        write_json(path, rows[-limit:])
