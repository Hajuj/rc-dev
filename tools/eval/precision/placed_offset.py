"""One episode of the cwd repo's manifest policy; print the placed bolt's xy offset from its bore in the fixture frame.
usage: prec_ep.py task seed profile"""
import importlib, io, json, sys, contextlib, urllib.request, math
import numpy as np
E="http://127.0.0.1:8090"
def post(p,b): return json.loads(urllib.request.urlopen(urllib.request.Request(E+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300).read())
task, seed, prof = sys.argv[1], int(sys.argv[2]), sys.argv[3]
mod, cls = json.load(open("manifest.json"))["entry_point"].split(":")
with contextlib.redirect_stdout(io.StringIO()):
    pol=getattr(importlib.import_module(mod),cls)(); pol.load()
r=post("/reset",{"task_id":task,"seed":seed,"options":{"profile":"eval"} if prof=="eval" else {},"render_pose":True})
obs,eid=r["observation"],r["episode_id"]; step=0; done=False; last=None
while not done and step<1200:
    with contextlib.redirect_stdout(io.StringIO()): a=pol.act({**obs,"episode_id":eid,"step":step})
    for act in (a["actions"] if a.get("type")=="action_chunk" else [a]):
        last=post("/step",{"episode_id":eid,"step":step,"render_pose":True,"action":{"type":"joint_delta","values":act["values"],"gripper":act["gripper"]}})
        obs,done=last["observation"],bool(last["done"]); step+=1
        if done or step>=1200: break
if not last.get("render_pose"):
    last=post("/step",{"episode_id":eid,"step":step,"render_pose":True,"action":{"type":"joint_delta","values":[0]*6,"gripper":obs.get("gripper",0)}}) if not done else last
rp=last.get("render_pose") or {}
from policy.common.kit import SEATS
def tilt(q):
    w,x,y,z=q; xz=2*(x*z-w*y); return round(math.degrees(math.acos(min(1,abs(xz)))),2)
fx=rp["bodies"]["fixture"]; base=np.array(rp["bodies"]["base_link"][:3]); w,x,y,z=fx[3:7]; yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)); c,s=math.cos(yaw),math.sin(yaw)
for n,(k,_) in rp["parts"].items():
    if "bolt" not in k: continue
    b=np.array(rp["bodies"][n][:3])
    rel=b[:2]-np.array(fx[:2]); local=np.array([c*rel[0]+s*rel[1], -s*rel[0]+c*rel[1]])*1000
    sid,st=min(SEATS.items(), key=lambda kv: math.hypot(*(local-np.array(kv[1].xy))))
    d=local-np.array(st.xy)
    if math.hypot(*d)<10: print(json.dumps({"task":task,"seed":seed,"prof":prof,"part":k,"seat":sid,"dx_mm":round(d[0],2),"dy_mm":round(d[1],2),"err_mm":round(math.hypot(*d),2),"tilt_deg":tilt(rp["bodies"][n][3:7]),"fix_yaw":round(yaw,3),"q":last.get("quality"),"limit":last.get("quality_limit"),"steps":step}))
