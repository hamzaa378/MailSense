"""CPU-only entry point; configure native thread pools before importing ML packages."""
import argparse,os,sys,json

def budget(profile,available,requested=None):
    if available<1:raise ValueError('Invalid CPU count')
    fraction={'background':.25,'balanced':.5,'performance':.75,'maximum':1}[profile]
    if requested is not None and not 1<=requested<=available:raise ValueError('Threads outside available CPU range')
    return requested if requested is not None else max(1,int(available*fraction))

def configure(profile='background',threads=None):
    available=os.cpu_count() or 1
    if hasattr(os,'sched_getaffinity'):available=len(os.sched_getaffinity(0))
    n=budget(profile,available,threads)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','RAYON_NUM_THREADS'):os.environ[k]=str(n)
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    return n,available

def restrict_affinity(n):
    """Best effort process-only restriction; never change other processes."""
    try:
        if hasattr(os,'sched_getaffinity') and hasattr(os,'sched_setaffinity'):
            allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(allowed[:n]));return len(os.sched_getaffinity(0))
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=wintypes.HANDLE
            h=k.GetCurrentProcess();process=ctypes.c_size_t();system=ctypes.c_size_t()
            k.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
            k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
            if k.GetProcessAffinityMask(h,ctypes.byref(process),ctypes.byref(system)):
                bits=[i for i in range(ctypes.sizeof(process)*8) if process.value&(1<<i)]
                if bits and k.SetProcessAffinityMask(h,sum(1<<i for i in bits[:n])):return min(n,len(bits))
    except (OSError,AttributeError,ValueError):pass
    return None

def windows_background_priority(kernel=None):
    """Use pointer-width HANDLE and explicit Win32 ABI, even on 64-bit Windows."""
    import ctypes
    from ctypes import wintypes
    try:
        k=kernel if kernel is not None else ctypes.WinDLL('kernel32',use_last_error=True)
        k.GetCurrentProcess.argtypes=[]
        k.GetCurrentProcess.restype=wintypes.HANDLE
        k.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        k.SetPriorityClass.restype=wintypes.BOOL
        return bool(k.SetPriorityClass(k.GetCurrentProcess(),0x00004000))
    except (OSError,AttributeError,ValueError,OverflowError,ctypes.ArgumentError):
        return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',choices=['background','balanced','performance','maximum'],default='background');p.add_argument('--threads',type=int);p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args();n,available=configure(a.profile,a.threads)
    affinity=restrict_affinity(n) if a.profile=='background' else None
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(n);torch.set_num_interop_threads(1)
    if torch.cuda.is_available():raise RuntimeError('CPU-only guard failed')
    priority='unchanged'
    if a.profile=='background':
        try:
            if os.name=='nt':
                if windows_background_priority():priority='below normal'
            elif hasattr(os,'nice'):os.nice(5);priority='nice +5'
        except OSError:pass
    print(json.dumps({'device':'cpu','logical_cpus':available,'thread_budget':n,'profile':a.profile,'process_priority':priority,'affinity_logical_cpus':affinity,'note':'Thread-pool limits are not a system-wide CPU utilization cap.'}),flush=True)
    from consolidated_v011 import main as run
    with threadpool_limits(limits=n):run(a.args[1:] if a.args[:1]==['--'] else a.args,{'threads':n,'profile':a.profile,'priority':priority,'affinity_logical_cpus':affinity})
if __name__=='__main__':main()
