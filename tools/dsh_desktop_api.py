"""Bounded client for the installed DSH Desktop session RPC (0.2.1-rc.3).

Uses Desktop's own authenticated loopback interface. Credentials stay in memory;
never prints the launch URL or cookie. No mouse/keyboard input or app patching.
"""
import argparse
import http.cookiejar
import json
from pathlib import Path
import re
import urllib.request
import uuid


class Desktop:
    def __init__(self,gui_log):
        text=Path(gui_log).read_text(encoding='utf-8',errors='replace')
        matches=re.findall(r'dsh web: (http://127\.0\.0\.1:\d+/\?token=\S+)',text)
        if not matches:raise RuntimeError('Desktop host is not ready yet')
        launch=matches[-1];self.base=launch.split('/?')[0]
        self.opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
        with self.opener.open(launch,timeout=15) as response:response.read()

    def rpc(self,method,args):
        if not re.fullmatch(r'(session|workspaces?|workspaceFiles)/[A-Za-z][A-Za-z0-9_]*',method):
            raise ValueError('Only declared session/workspace RPC methods')
        body={'type':'client-request','rpcId':uuid.uuid4().hex,'method':method,'payload':{'args':args}}
        request=urllib.request.Request(self.base+'/api/'+method,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with self.opener.open(request,timeout=60) as response:envelope=json.load(response)
        result=envelope['result']
        if result.get('ok') is not True:raise RuntimeError(json.dumps(result.get('error'),ensure_ascii=False))
        return result.get('value')

    def create(self,cwd):
        return self.rpc('session/create',{'request':{'cwd':str(Path(cwd).resolve())}})

    def prompt_once(self,session_id,task_file,evidence):
        task_file,evidence=Path(task_file).resolve(),Path(evidence).resolve()
        marker=evidence/'initial_prompt.json'
        if marker.exists():raise FileExistsError('Never send a second producer prompt or resume this round')
        request={'sessionId':session_id,'requestId':uuid.uuid4().hex,'mode':'queue',
                 'content':[{'type':'text','text':task_file.read_text(encoding='utf-8-sig')}],'clientTimeZone':'Asia/Tokyo'}
        marker.write_text(json.dumps({'session_id':session_id,'request_id':request['requestId'],'task_file':str(task_file),'state':'submitting'},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        result=self.rpc('session/prompt',{'request':request})
        marker.write_text(json.dumps({'session_id':session_id,'request_id':request['requestId'],'task_file':str(task_file),'state':'accepted','response':result},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gui-log',type=Path,required=True);p.add_argument('--request',type=Path,required=True)
    a=p.parse_args();j=json.loads(a.request.read_text(encoding='utf-8-sig'));print(json.dumps(Desktop(a.gui_log).rpc(j['method'],j.get('args',{})),ensure_ascii=False))
