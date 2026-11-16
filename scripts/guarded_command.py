"""Run one project preparation/evaluation command under the local resource guard.

Do not wrap runners which already acquire the project training lock themselves.
"""
from pathlib import Path
import argparse,json,math,os,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from eeg_bci.resources import acquire_training_lock,wait_guarded

def terminate_process_group(process):
    """Reap the supervised process, escalating even if cleanup is interrupted."""
    if process.poll() is not None:
        process.wait()
        return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:pass
    try:process.wait(timeout=5)
    except BaseException:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--minutes',type=float,required=True)
    ap.add_argument('command',nargs=argparse.REMAINDER)
    args=ap.parse_args();command=args.command
    if command[:1]==['--']:command=command[1:]
    if not command or not math.isfinite(args.minutes) or not 0<args.minutes<=120:ap.error('Require command and positive limit <=120minutes')
    lock=acquire_training_lock()
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2',MPLCONFIGDIR=str(ROOT/'artifacts/matplotlib-config'))
    status_path=ROOT/'artifacts'/'guarded-commands'/f'{time.time_ns()}.json'
    status_path.parent.mkdir(parents=True,exist_ok=True)
    child=subprocess.Popen(command,cwd=ROOT,env=env,start_new_session=True)
    try:code=wait_guarded(child,args.minutes*60)
    except BaseException as exc:
        terminate_process_group(child)
        status_path.write_text(json.dumps({'status':'incomplete','reason':f'{type(exc).__name__}: {exc}','returncode':child.returncode},indent=2)+'\n')
        print(f'Guard stopped command: {type(exc).__name__}: {exc}',file=sys.stderr)
        if isinstance(exc,(KeyboardInterrupt,SystemExit)):raise
        raise SystemExit(124) from exc
    status_path.write_text(json.dumps({'status':'completed' if code==0 else 'failed','returncode':code},indent=2)+'\n')
    raise SystemExit(code)
if __name__=='__main__':main()
