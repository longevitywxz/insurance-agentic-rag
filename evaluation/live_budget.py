import json, os, sqlite3, time
from pathlib import Path
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parents[1]
load_dotenv(ROOT/'.env')
PATH=ROOT/'runs/live-budget.sqlite'
MAX_REQUESTS=60 if 'insurance' in ROOT.name else 20

def initialize():
    PATH.parent.mkdir(exist_ok=True)
    if PATH.exists(): raise RuntimeError('Ledger exists. Archive it before intentionally starting another paid experiment; never reset an active ledger.')
    with sqlite3.connect(PATH) as conn:
        conn.execute('CREATE TABLE calls(id INTEGER PRIMARY KEY, project TEXT, operation TEXT, at REAL)')

def reserve(project, operation):
    with sqlite3.connect(PATH, timeout=10) as conn:
        conn.execute('BEGIN IMMEDIATE')
        if conn.execute('SELECT count(*) FROM calls').fetchone()[0]>=MAX_REQUESTS: raise RuntimeError('Budget exhausted')
        conn.execute('INSERT INTO calls(project,operation,at) VALUES (?,?,?)',(project,operation,time.time()))

def key():
    value=os.getenv('RAG_API_KEY') or os.getenv('HMX_MODEL_KEY') or os.getenv('DASHSCOPE_API_KEY')
    if not value: raise RuntimeError('Set server-side RAG_API_KEY or HMX_MODEL_KEY')
    return value

def summary():
    with sqlite3.connect(PATH) as conn:
        rows=conn.execute('SELECT project,operation,count(*) FROM calls GROUP BY project,operation').fetchall()
    n=sum(r[2] for r in rows)
    return {'requests':n,'maxRequests':MAX_REQUESTS,'reservedUpperCny':round(n*.06,2),'notInvoice':True,'operations':[{'project':p,'operation':o,'requests':n} for p,o,n in rows]}
