import json
import urllib.request
u="http://127.0.0.1:8310"
m=json.load(urllib.request.urlopen(u+"/v1/models"))["data"][0]["id"]
b={"model":m,"stream":False,"temperature":0,"max_tokens":6,"logprobs":True,"top_logprobs":3,"messages":[{"role":"user","content":"Say hi"}],"chat_template_kwargs":{"enable_thinking":False}}
r=json.load(urllib.request.urlopen(urllib.request.Request(u+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})))
print(json.dumps(r)[:900])
