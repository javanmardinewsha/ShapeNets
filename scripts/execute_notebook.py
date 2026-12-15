"""Execute one case in the active environment and retain a machine-readable run record."""
from pathlib import Path
import os,sys,json,time,hashlib,platform
import nbformat
from nbclient import NotebookClient
from jupyter_client.manager import KernelManager
from jupyter_client.kernelspec import KernelSpec
repo=Path(__file__).resolve().parents[1]
path=Path(sys.argv[1]).resolve()
os.environ['JUPYTER_PATH']=str(Path(sys.prefix)/'share/jupyter')
if sys.platform=='win32':
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
n=nbformat.read(path,as_version=4)
out=repo/'outputs/executed';out.mkdir(parents=True,exist_ok=True)
started=time.perf_counter()
def progress(cell,cell_index,**kwargs):
    if cell.cell_type=='code':print(f'{path.name}: cell {cell_index}',flush=True)
kernel=KernelManager(kernel_name='python3')
kernel._kernel_spec=KernelSpec(
    argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
    display_name='Python 3',language='python',
)
client=NotebookClient(n,timeout=7200,km=kernel,resources={'metadata':{'path':str(path.parent)}},on_cell_start=progress)
status='passed'
try:client.execute()
except BaseException:
    status='failed';raise
finally:
    nbformat.write(n,out/path.name)
    record={'notebook':str(path.relative_to(repo)),'status':status,'seconds':time.perf_counter()-started,
            'python':sys.version,'python_prefix':sys.prefix,'platform':platform.platform(),
            'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'smoke_steps':os.environ.get('SHAPENETS_SMOKE_STEPS','0'),
            'errors':[{'cell':i,'name':o.ename,'value':o.evalue} for i,c in enumerate(n.cells) if c.cell_type=='code' for o in c.outputs if o.output_type=='error']}
    (out/(path.stem+'_run.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record,indent=2),flush=True)
