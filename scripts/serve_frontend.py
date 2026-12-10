from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import argparse

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=5173);parser.add_argument('--api-port',type=int,required=True);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]/'frontend'
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*a,**kw):super().__init__(*a,directory=str(root),**kw)
        def log_message(self,*a):pass
        def forward(self):
            length=int(self.headers.get('Content-Length','0'))
            if length>9*1024*1024:self.send_error(413);return
            headers={key:self.headers[key] for key in ('Content-Type','Authorization') if key in self.headers}
            req=Request('http://127.0.0.1:'+str(args.api_port)+self.path,data=self.rfile.read(length) if length else None,headers=headers,method=self.command)
            try:response=urlopen(req,timeout=180)
            except HTTPError as e:response=e
            with response:
                body=response.read();self.send_response(response.status)
                self.send_header('Content-Type',response.headers.get('Content-Type','application/json'))
                self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path.startswith(('/api/','/docs','/openapi.json','/health')):return self.forward()
            super().do_GET()
        do_POST=forward
        do_PATCH=forward
        do_DELETE=forward
    print(f'Frontend http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
if __name__=='__main__':main()
