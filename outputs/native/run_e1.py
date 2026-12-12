"""Run both binaries per snapshot and publish a CSV only after the oracle comparison."""
import argparse
import concurrent.futures as cf
from pathlib import Path
import subprocess

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('scale',type=int)
    p.add_argument('--seeds',nargs='+',type=int,default=[20261030])
    p.add_argument('--data',default='work/data')
    p.add_argument('--bin-dir',default='work')
    p.add_argument('--out',default='outputs/results/e1_wsl')
    args=p.parse_args()
    out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    d=Path(args.data); binaries=Path(args.bin_dir)
    def run(seed):
        prefix=f'{args.scale}_{seed}'
        cmd=[d/(prefix+'.index'),args.base,d/'confirm.raw',d/'attr.raw',d/f'del{args.scale}.raw',str(args.scale),str(seed),d/(prefix+'.oracle')]
        cmds=[]
        for name in ['e1_ref','e1_obs']:
            cmdline=[str(binaries/name),*map(str,cmd)]
            cmds.append(' '.join(cmdline))
            with (out/(prefix+'.tmp')).open('w') as f: subprocess.run(cmdline,stdout=f,check=True)
        (out/(prefix+'.tmp')).replace(out/(prefix+'.csv'))
        (out/(prefix+'_cmd.txt')).write_text('\n'.join(cmds)+'\n')
    with cf.ThreadPoolExecutor(max_workers=len(args.seeds)) as pool:
        list(pool.map(run,args.seeds))
if __name__=='__main__': main()
