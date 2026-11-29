"""At the INSERT phase: controller's held-bolt tip + bore mouth vs GT. usage: held_acc.py task seed"""
import io, json, sys, contextlib, urllib.request, math
import numpy as np
E="http://127.0.0.1:8090"
def post(p,b): return json.loads(urllib.request.urlopen(urllib.request.Request(E+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=300).read())
from policy.learned.scene_policy import ScenePolicy
from policy.controller.state_machine import Phase
from policy.controller.grasp import quat_to_matrix, bolt_axis_points, hole_mouth
from policy.common.kit import SEATS
task, seed = sys.argv[1], int(sys.argv[2])
import policy.controller.state_machine as SMm
CAP={}
_orig=None
for nm in dir(SMm):
    cls=getattr(SMm,nm)
    if isinstance(cls,type) and hasattr(cls,"_insert_bolt"): SM=cls
_orig=SM._insert_bolt
def _wrap(self, scene, placement, target):
    if "tip" not in CAP:
        part=scene.part(placement.part_track_id); pos,ax=self._held_bolt(scene, part, self.kin.tcp(target))
        CAP.update(G=self.state.bolt_grasp_tcp.rotation[2,2], R=self.kin.tcp(target).rotation, tip=pos+ax*bolt_axis_points(part.kit)["tip"], mouth=hole_mouth(scene.fixture, SEATS[placement.seat].xy), kit=part.kit, pid=part.part_id, seat=placement.seat, fyaw=scene.fixture.yaw)
    return _orig(self, scene, placement, target)
SM._insert_bolt=_wrap
with contextlib.redirect_stdout(io.StringIO()): pol=ScenePolicy(); pol.load()
r=post("/reset",{"task_id":task,"seed":seed,"render_pose":True}); rp,obs,eid=r["render_pose"],r["observation"],r["episode_id"]
base=np.array(rp["bodies"]["base_link"][:3])
fx=rp["bodies"]["fixture"]; w,x,y,z=fx[3:7]; gyaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
step=0; done=False; reported=set()
while step<1200 and not done:
    with contextlib.redirect_stdout(io.StringIO()): a=pol.act({**obs,"episode_id":eid,"step":step})
    ep=next((v for v in vars(pol).values() if hasattr(v,"controller")),None)
    c=getattr(ep,"controller",None)
    if "tip" in CAP and "ins" not in reported:
        reported.add("ins")
        tip=CAP["tip"]; mouth=CAP["mouth"]
        class _P: pass
        part=_P(); part.part_id=CAP["pid"]; part.kit=CAP["kit"]; pl=_P(); pl.seat=CAP["seat"]
        g=post("/step",{"episode_id":eid,"step":step,"render_pose":True,"action":{"type":"joint_delta","values":[0]*6,"gripper":pol.state.gripper}}); step+=1; obs=g["observation"]
        rp2=g["render_pose"]; name=[n for n,(k,_) in rp2["parts"].items() if k==part.part_id][0]; b=rp2["bodies"][name]
        gax=quat_to_matrix(b[3:7])[:,0]; gtip=np.array(b[:3])-base+gax*bolt_axis_points(part.kit)["tip"]
        # GT mouth: seat xy in GT fixture frame
        sx,sy=np.array(SEATS[pl.seat].xy)/1000; gm=np.array(fx[:2])-base[:2]+[math.cos(gyaw)*sx-math.sin(gyaw)*sy, math.sin(gyaw)*sx+math.cos(gyaw)*sy]
        dtcp=CAP["R"].T@(tip-gtip)*1e3
        print(f"{task} s{seed}: grasp_z_zz {CAP['G']:.3f} tcp-frame err ({dtcp[0]:+.2f},{dtcp[1]:+.2f},{dtcp[2]:+.2f})"); print(f"{task} s{seed}: held-tip est-GT xy ({(tip[0]-gtip[0])*1e3:+.2f},{(tip[1]-gtip[1])*1e3:+.2f}) mm; bore mouth est-GT xy ({(mouth[0]-gm[0])*1e3:+.2f},{(mouth[1]-gm[1])*1e3:+.2f}) mm; fixture yaw err {math.degrees(CAP['fyaw']-gyaw):+.3f} deg")
        break
    for act in (a["actions"] if a.get("type")=="action_chunk" else [a]):
        resp=post("/step",{"episode_id":eid,"step":step,"action":{"type":"joint_delta","values":act["values"],"gripper":act["gripper"]}}); obs=resp["observation"]; step+=1; done=resp["done"]
        if done: break
