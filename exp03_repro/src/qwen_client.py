from __future__ import annotations
import json,time,re,requests
class QwenClient:
    def __init__(self,base,model,api_key='',timeout=180):
        self.base=base.rstrip('/');self.model=model;self.api_key=api_key;self.timeout=timeout
    def _url(self):return self.base+'/v1/chat/completions' if not self.base.endswith('/v1') else self.base+'/chat/completions'
    def classify_looming(self,seq):
        rows='\n'.join(f'{i}: angular={r[0]:.6f}, elevation={r[1]:.6f}, expansion={r[2]:.6f}' for i,r in enumerate(seq))
        prompt=("You are given the early visual trajectory of an approaching object. Classify whether it is on a direct collision course with the observer (HIT) or is a near-miss (MISS). "
                "Use the angular size, elevation offset and angular expansion over time. Reply with exactly HIT or MISS.\n"+rows)
        h={'Content-Type':'application/json'}
        if self.api_key:h['Authorization']='Bearer '+self.api_key
        payload={'model':self.model,'messages':[{'role':'user','content':prompt}],'temperature':0,'max_tokens':8}
        t=time.perf_counter();r=requests.post(self._url(),headers=h,json=payload,timeout=self.timeout);lat=time.perf_counter()-t;r.raise_for_status();d=r.json()
        msg=d['choices'][0]['message'];txt=(msg.get('content') or '').strip().upper();pred=1 if re.search(r'\bHIT\b',txt) else 0 if re.search(r'\bMISS\b',txt) else None
        return {'prediction':pred,'text':txt[:200],'usage':d.get('usage',{}),'latency_s':lat}
