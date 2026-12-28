"""Run the local Dive station or verify both front ends using separate real Isaac trials."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from t701_dive.jobs import Jobs, Settings, DEFAULT_KIT
from t701_dive.isaac_task import write_json
from t701_dive.model import require
from t701_dive.station import IsaacStation

CLIENTS = json.loads((ROOT/"t701_dive/clients.json").read_text(encoding="utf8"))


def checkout(folder, key):
    client = CLIENTS[key]
    repo, rev = client["repo"], client["rev"]
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            repo_dir = Path(tmp)/"repo"
            subprocess.run(["git","clone","--no-checkout","--filter=blob:none",
                            "https://github.com/"+repo+".git",str(repo_dir)],check=True)
            subprocess.run(["git","-c","core.autocrlf=false","checkout","--detach",rev],cwd=repo_dir,check=True)
            repo_dir.rename(folder)
    # Also accept a source export without a .git directory. Check every file the harness loads.
    for name, expected in client["files"].items():
        data = (folder/name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == expected,
                f"Unexpected source {folder/name}. Use a separate directory for {repo} at {rev}.")


def qwen_trigger(qw):
    # Never modify the installed desktop client. Load its actual shortcut from a disposable copy.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)/"client"
        folder.mkdir()
        for name in CLIENTS["qw"]["files"]:
            source = (qw/name).read_text(encoding="utf8")
            (Path(tmp)/name).write_text(source, encoding="utf8", newline="\n")
        patch = (ROOT/"t701_dive/qwendive.patch").read_text(encoding="utf8")
        subprocess.run(["git","apply","-"],input=patch.encode("utf8"),cwd=tmp,check=True)
        code = (
            "import sys; sys.path[:0] = sys.argv[1:]; "
            "from local_shortcuts import try_execute_local_shortcut as run; "
            "print(run('T701 雙臂取放').label)"
        )
        out = subprocess.check_output([sys.executable,"-I","-c",code,str(folder),str(ROOT)],cwd=tmp,
                                      text=True,timeout=45)
        receipt = out.strip().splitlines()[-1]
        require(receipt.startswith("T701 "), "QwenDive did not acknowledge the task")
        return receipt.split()[-1]


def lv_trigger(lv):
    # Node executes the actual upstream stationSocket factory and the same sender as the UI button.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(lv/"app/web/runtime.js", folder/"runtime.mjs")
        shutil.copyfile(ROOT/"t701_dive/lv_task.js", folder/"task.mjs")
        code = """
globalThis.location = {search:'?station=1',origin:'http://127.0.0.1:18771'}
let button, stateNow
globalThis.document = {
 documentElement:{hasAttribute:()=>false},
 createElement:tag=>({tag}),
 querySelector:name=>name==='.actions' ? {prepend:(_progress,b)=>{button=b}} : null,
}
const {stationSocket}=await import('./runtime.mjs')
const {mountTask}=await import('./task.mjs')
const ws=stationSocket('/control')
const paint=mountTask(()=>ws,()=>stateNow)
const timer=setTimeout(()=>process.exit(2), 12000)
let submitted=false, previous
ws.onmessage=({data})=>{
 const {info,state,error}=JSON.parse(data)
 if(error)throw Error(error)
 if(info && !info.simulation_only)throw Error('Not an Isaac station')
 if(!state)return
 stateNow=state
 paint(state,true)
 if(!submitted){
   submitted=true
   previous=state.job.id
   if(button.disabled)throw Error('Task button disabled')
   button.onclick()
 }else if(state.job.source==='lv-skydive' && state.job.id && state.job.id!==previous){
   console.log(state.job.id)
   clearTimeout(timer)
   ws.close()
 }
}
"""
        (folder/"run.mjs").write_text(code,encoding="utf8")
        return subprocess.check_output(["node","run.mjs"],cwd=tmp,text=True,timeout=20).strip()


async def verify(jobs, args):
    results = []
    attempts = (("qwendive",qwen_trigger,args.qw_root), ("lv-skydive",lv_trigger,args.lv_root))
    for source, trigger, path in attempts:
        try:
            receipt = await asyncio.to_thread(trigger,path)
            require(jobs.job.get("source")==source and jobs.job["id"]==receipt,
                    "unmatched frontend receipt")
            await jobs.task
            results.append(dict(jobs.job, receipt_matched=True))
        except Exception as error:
            jobs.stop()
            if jobs.task:
                await jobs.task
            results.append(dict(source=source,status="FAILED",receipt_matched=False,error=str(error)))
        write_json(jobs.root/"validation.json",dict(status="INCOMPLETE",trials=results))
    passed = all(x["status"]=="PASSED" and x["receipt_matched"] for x in results)
    blocked = all(x["status"]=="BLOCKED" for x in results)
    summary = dict(status="PASSED" if passed else "BLOCKED" if blocked else "FAILED",
                   trials=results, hardware_writes=False,
                   client_revisions={c["repo"]:c["rev"] for c in CLIENTS.values()})
    write_json(jobs.root/"validation.json",summary)
    print(json.dumps(summary,indent=2))
    return 0 if passed else 2 if blocked else 1


async def main(args):
    out = ROOT/"outputs"/"dive"/uuid.uuid4().hex
    jobs = Jobs(out,Settings(kit=args.isaac_root.resolve() if sys.platform=="win32" else args.isaac_root,
                             sdk_port=args.sdk_port,headless=not args.gui,timeout=args.timeout))
    station = IsaacStation(jobs,args.lv_root)
    async with station.listen():
        print(f"Isaac-only | http://127.0.0.1:18771/ | {out}",flush=True)
        try:
            if args.mode=="verify":
                return await verify(jobs,args)
            await asyncio.Future()
        finally:
            jobs.stop()
            if jobs.task:
                await jobs.task


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("serve","verify"))
    parser.add_argument("--isaac-root",type=Path,default=DEFAULT_KIT)
    parser.add_argument("--lv-root",type=Path,default=ROOT/"external/LV-Skydive")
    parser.add_argument("--qw-root",type=Path,default=ROOT/"external/QwenDive")
    parser.add_argument("--fetch-clients",action="store_true",help="Fetch pinned sources into missing directories")
    parser.add_argument("--sdk-port",type=int,default=18712)
    parser.add_argument("--timeout",type=int,default=3600,help="Maximum seconds per simulation")
    parser.add_argument("--gui",action="store_true",help="Show Isaac Sim window")
    args=parser.parse_args()
    if not args.fetch_clients:
        require(args.lv_root.is_dir() and (args.mode == "serve" or args.qw_root.is_dir()),
                "Missing client checkout. Use --fetch-clients to fetch pinned sources.")
    checkout(args.lv_root,"lv")
    if args.mode=="verify":
        checkout(args.qw_root,"qw")
    try:
        raise SystemExit(asyncio.run(main(args)))
    except KeyboardInterrupt:
        raise SystemExit(130)
