"""Bounded HTTPS reader with allowlist, DNS pinning, TLS and robots checks."""
import hashlib
import http.client
import ipaddress
import os
import socket
import ssl
import threading
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from bs4 import BeautifulSoup

AGENT = 'EvolutionKnowledgeBot/1.0'
MAX_BYTES = 2_000_000
_robots = {}
_lock = threading.Lock()
_last = {}

def checked_url(url):
    p = urlsplit(url)
    hosts = {h.strip().lower() for h in os.getenv('RAG_WEB_ALLOWED_HOSTS',
        'support.apple.com,www.dell.com,dl.dell.com').split(',') if h.strip()}
    if (p.scheme != 'https' or not p.hostname or p.username or p.password or
            p.port not in (None,443) or p.hostname.lower() not in hosts):
        raise ValueError('Use HTTPS on RAG_WEB_ALLOWED_HOSTS, without credentials or custom ports')
    if len(url)>2000 or any(ord(c)<32 for c in url):raise ValueError('Invalid source URL')
    return urlunsplit(('https',p.netloc.lower(),p.path or '/',p.query,''))

def request_public(url, headers=None):
    """Pin to validated address; do not resolve the target again when connecting."""
    url = checked_url(url)
    for _ in range(4):
        p=urlsplit(url)
        rows=socket.getaddrinfo(p.hostname,443,type=socket.SOCK_STREAM)
        ips=list(dict.fromkeys(row[4][0] for row in rows))
        if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
            raise ValueError('Private/local/reserved DNS targets forbidden')
        with _lock:
            delay=max(0,1-(time.monotonic()-_last.get(p.hostname,0)))
            if delay:time.sleep(delay)
            _last[p.hostname]=time.monotonic()
        conn=http.client.HTTPSConnection(p.hostname,timeout=12)
        def connect():
            raw=socket.create_connection((ips[0],443),timeout=12)
            try:conn.sock=ssl.create_default_context().wrap_socket(raw,server_hostname=p.hostname)
            except Exception:raw.close();raise
        conn.connect=connect
        try:
            conn.request('GET',p.path+('?' + p.query if p.query else ''),headers={
                'User-Agent':AGENT,'Accept-Encoding':'identity',**(headers or {})})
            response=conn.getresponse();status=response.status
            meta={k.lower():v for k,v in response.getheaders()}
            if status in (301,302,303,307,308):
                url=checked_url(urljoin(url,meta.get('location','')));continue
            data=response.read(MAX_BYTES+1)
            if len(data)>MAX_BYTES:raise ValueError('Page exceeds 2MB limit')
            return status,meta,data,url
        finally:conn.close()
    raise ValueError('Redirect limit exceeded')

def robots_allowed(url):
    p=urlsplit(checked_url(url));origin='https://'+p.netloc
    cached=_robots.get(origin)
    if not cached or time.time()-cached[0]>300:
        status,_,raw,_=request_public(origin+'/robots.txt')
        if status in (404,410):lines=[]
        elif status==200:lines=raw.decode('utf-8',errors='replace').splitlines()
        else:raise ValueError('robots.txt unavailable or denied')
        parser=RobotFileParser();parser.parse(lines);_robots[origin]=(time.time(),parser)
    return _robots[origin][1].can_fetch(AGENT,url)

@dataclass
class WebSnapshot:
    url:str
    title:str
    text:str
    sha256:str
    etag:str|None
    last_modified:str|None
    not_modified:bool=False

def fetch_source(url, etag=None, last_modified=None):
    url=checked_url(url)
    if not robots_allowed(url):raise ValueError('robots.txt disallows this page')
    headers={}
    if etag:headers['If-None-Match']=etag
    if last_modified:headers['If-Modified-Since']=last_modified
    status,meta,raw,final=request_public(url,headers)
    if final!=url and not robots_allowed(final):raise ValueError('Redirect target disallowed by robots.txt')
    if status==304:return WebSnapshot(final,'','','',etag,last_modified,True)
    if status!=200:raise ValueError('Source returned HTTP '+str(status))
    mime=meta.get('content-type','').split(';')[0].lower()
    if mime=='application/pdf':
        from app.services.text_processing import DocumentParser
        title=urlsplit(final).path.rsplit('/',1)[-1]
        text='\n\n'.join(p.text for p in DocumentParser().parse('source.pdf',raw))
    elif mime in ('text/html','application/xhtml+xml','text/plain'):
        if mime=='text/plain':title=final;text=raw.decode('utf-8',errors='replace')
        else:
            soup=BeautifulSoup(raw,'html.parser')
            for node in soup(['script','style','nav','footer','aside','noscript','form']):node.decompose()
            title=soup.title.get_text(' ',strip=True) if soup.title else final
            main=soup.find('main') or soup.find('article') or soup.body or soup
            text=main.get_text('\n',strip=True)
    else:raise ValueError('Source must be public HTML, text or text PDF')
    text='\n'.join(line.strip() for line in text.splitlines() if line.strip())
    if len(text)<80:raise ValueError('Insufficient readable content; login/JS-only/scan pages not imported')
    digest=hashlib.sha256(text.encode()).hexdigest()
    return WebSnapshot(final,title[:300],text,digest,meta.get('etag'),meta.get('last-modified'))
