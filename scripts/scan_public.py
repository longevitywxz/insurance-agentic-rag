from pathlib import Path
import re, sys
ROOT=Path(__file__).resolve().parents[1]
EXCLUDE={'.git','.venv','__pycache__','.pytest_cache','storage','runs','node_modules','test-runs'}
bad=[]
for p in ROOT.rglob('*'):
    if not p.is_file() or any(part in EXCLUDE for part in p.relative_to(ROOT).parts): continue
    rel=p.relative_to(ROOT).as_posix()
    if p.name=='.env' or (p.name.startswith('.env.') and p.name!='.env.example'):
        bad.append((rel,'environment file'));continue
    if p.suffix in ('.db','.sqlite','.pem','.key','.p12'):
        bad.append((rel,'private runtime file'));continue
    if p.suffix not in ('.py','.js','.json','.html','.md','.txt','.yml','.yaml','.toml'):continue
    text=p.read_text(encoding='utf-8',errors='replace')
    if re.search(r'\bsk-[a-zA-Z0-9_-]{24,}\b',text):bad.append((rel,'API key pattern'))
    if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',text):bad.append((rel,'private key'))
    if re.search(r'\b(?:github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30,})\b',text):bad.append((rel,'GitHub credential'))
if bad:
    for path,reason in bad:print(path+': '+reason)
    sys.exit(1)
print('PASS: no credential patterns or private runtime files in source release scope')
