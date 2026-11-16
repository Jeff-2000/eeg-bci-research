"""Conservative local process watchdog; macOS training must be on AC power."""
from pathlib import Path
import os
import shutil
import signal
import stat
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]

def managed_bytes():
    # One non-following stat avoids the is_file/stat race during atomic history
    # replacement. Only ENOENT from a vanished entry is safe to skip. Permission
    # and other persistent inspection failures must propagate to the watchdog.
    total=0
    for name in ('data','runs','artifacts','.venv','vendor','exports'):
        for path in (ROOT/name).rglob('*'):
            try:info=path.stat(follow_symlinks=False)
            except FileNotFoundError:continue
            if stat.S_ISREG(info.st_mode):total+=info.st_size
    return total

def _linux_power_connected(power_root=Path('/sys/class/power_supply')):
    supplies=list(power_root.iterdir()) if power_root.exists() else []
    battery_present=False
    for supply in supplies:
        kind=(supply/'type').read_text().strip() if (supply/'type').exists() else ''
        if kind=='Battery':battery_present=True
        if kind in ('Mains','USB','USB_C') and (supply/'online').exists():
            if (supply/'online').read_text().strip()=='1':return True
    # Rack servers often lack battery/AC telemetry. An operator must explicitly
    # attest mains power; this is never inferred and cannot override macOS.
    return not battery_present and os.environ.get('EEG_AUDIT_POWER_ATTESTATION')=='mains-confirmed'

def power_connected():
    if sys.platform=='darwin':
        result = subprocess.run(['pmset','-g','batt'],capture_output=True,text=True,check=True)
        return "Now drawing from 'AC Power'" in result.stdout
    if sys.platform.startswith('linux'):return _linux_power_connected()
    raise RuntimeError('Unsupported power-monitoring platform')

def terminate_process_group(process):
    """Reap a cancelled supervised child, escalating if its wait is interrupted."""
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


def wait_guarded(process, seconds):
    """Normalize monitor failures so runner parents terminate their child.

    Timeout/resource violations retain their existing types. Unexpected ordinary
    monitoring errors become RuntimeError, which all current runner parent guards
    catch. Interrupts centrally reap the child for legacy callers before being
    propagated; this does not create a caller's cancellation-status record.
    """
    try:
        return _wait_guarded(process,seconds)
    except (KeyboardInterrupt,SystemExit):
        terminate_process_group(process)
        raise
    except (TimeoutError,RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f'Resource monitoring failed: {type(exc).__name__}: {exc}') from exc


def _wait_guarded(process, seconds):
    """Check every two seconds; fail closed when monitoring is unavailable.

    RSS is process resident memory, not a claim of total system/GPU accounting.
    Apple unified memory and thermal effects require conservative budgets.
    """
    deadline = time.monotonic()+seconds
    over_cpu = 0
    cpu_limit = 70*(os.cpu_count() or 8)
    while process.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError('Approved wall-time limit exceeded')
        if not power_connected():
            raise RuntimeError('External power disconnected')
        if managed_bytes() > 10_000_000_000:
            raise RuntimeError('10 GB managed-data/artifact budget exceeded')
        if shutil.disk_usage(ROOT).free < 10*2**30:
            raise RuntimeError('Free-disk reserve below 10 GiB')
        try:
            out = subprocess.run(['ps','-p',str(process.pid),'-o','rss=,%cpu='],
                                 check=True,capture_output=True,text=True).stdout.split()
        except subprocess.CalledProcessError:
            if process.poll() is not None: break
            raise RuntimeError('Cannot monitor process resources; refusing unmonitored training')
        if len(out) != 2:
            if process.poll() is not None: break
            raise RuntimeError('Invalid process monitoring response')
        if int(out[0])*1024 > 4*2**30:
            raise RuntimeError('Conservative 4 GiB process RSS limit exceeded')
        # ps %CPU is per core; local M2 has eight cores (limit560%).
        over_cpu = over_cpu+1 if float(out[1]) > cpu_limit else 0
        if over_cpu >= 5:
            raise RuntimeError('CPU utilization above 70% of reported cores for five samples')
        time.sleep(min(2,max(0,deadline-time.monotonic())))
    return process.returncode

def acquire_training_lock():
    """Return a held advisory lock; caller must retain it until job completion."""
    import fcntl
    path=ROOT/'artifacts/training.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open('a+')
    try:
        fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        raise RuntimeError('Another training session holds the project lock')
    if not power_connected():
        stream.close();raise RuntimeError('External power required before launching training')
    stream.seek(0);stream.truncate();stream.write(str(os.getpid())+'\n');stream.flush()
    return stream
