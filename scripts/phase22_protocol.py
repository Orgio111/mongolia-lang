import json, subprocess, sys
from pathlib import Path
for enc in ('utf-16','utf-8'):
    p=subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def send(method,params,id=None):
        obj=dict(jsonrpc='2.0',method=method,params=params)
        if id is not None: obj['id']=id
        data=json.dumps(obj).encode()
        p.stdin.write(f'Content-Length: {len(data)}\r\n\r\n'.encode()+data);p.stdin.flush()
    def read():
        headers={}
        while (line:=p.stdout.readline())!=b'\r\n':
            assert line
            k,v=line.split(b':',1);headers[k.lower()]=v
        return json.loads(p.stdout.read(int(headers[b'content-length'])))
    send('initialize',{'capabilities':{'general':{'positionEncodings':[enc]}}},1)
    assert read()['result']['capabilities']['positionEncoding']==enc
    send('initialized',{})
    source=Path('examples/matmul_mn.mn').read_text()
    uri='file:///matrix.mn'
    doc={'uri':uri,'version':1,'text':source,'languageId':'mongolia'}
    send('textDocument/didOpen',{'textDocument':doc})
    assert read()['params']['diagnostics']==[]
    src='функц   f() -> i64 { return 1; }\nfn main(){ print(f()); }'
    send('textDocument/didChange',{'textDocument':dict(uri=uri,version=2),'contentChanges':[{'text':src}]})
    assert read()['params']['diagnostics']==[]
    cmd={'textDocument':{'uri':uri},'position':{'line':1,'character':17}}
    send('textDocument/definition',cmd,2)
    assert read()['result']['range']['start']=={'line':0,'character':8 if enc=='utf-16' else 13}
    send('textDocument/formatting',cmd,3)
    assert len(read()['result'])==1
    loc=cmd['position']
    send('textDocument/didChange',{'textDocument':dict(uri=uri,version=3),'contentChanges':[{'range':{'start':loc,'end':dict(line=1,character=18)},'text':'unknown'}]})
    assert read()['params']['diagnostics'][0]['severity']==1
    send('shutdown',{},4);assert read()['result'] is None
    send('exit',{});p.stdin.close();assert p.wait(timeout=5)==0
