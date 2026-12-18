"""Gather byte-identical legacy analysis helpers into an ignored audit folder."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import tarfile

ROOT=Path(__file__).resolve().parent.parent
ARCHIVE_SHA='8c9022cd8454290871ea90fb5a46e4ffa86667c15687ad6a17ce378bb93cccb5'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def prepare(output_dir=None):
    out=Path(output_dir) if output_dir else ROOT/'.audit/legacy/helpers'
    script=ROOT/'code/n2_n3/A5_N3_analyze_id_sensitivity.py'
    tree=ast.parse(script.read_text(encoding='utf-8'))
    hashes=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='HELPER_HASHES' for t in n.targets))
    archive=ROOT/'data/raw/a5_e3_results.tar.gz'
    if sha(archive.read_bytes()) != ARCHIVE_SHA:
        raise ValueError('E3 archive differs from the verified release')
    archive_helpers={}
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            if member.isfile() and '/' not in member.name and member.name.endswith('.py'):
                archive_helpers[member.name]=tar.extractfile(member).read()
        cfg=json.load(tar.extractfile('e3_original_backtest_v1/run_config.json'))['configuration']
        binding=json.load(tar.extractfile('e3_original_preflight_6brnct9u/binding.json'))['binding']
    required=dict(hashes)
    for name,h in binding['helper_sha256'].items():
        if name in required and required[name]!=h:
            raise ValueError('Conflicting frozen helper hashes: '+name)
        required[name]=h
    required['A5_E3_runtime_preflight.py']=binding['script_sha256']
    required['A5_E3_run_original_backtest.py']=cfg['script_sha256']
    out.mkdir(parents=True,exist_ok=True)
    provenance=[]
    for name,h in sorted(required.items()):
        if Path(name).name != name:
            raise ValueError('Unsafe helper filename')
        source=None;data=None
        for candidate in sorted((ROOT/'code').rglob(name)):
            b=candidate.read_bytes()
            if sha(b)==h:
                source=candidate.relative_to(ROOT).as_posix();data=b;break
        if data is None and name in archive_helpers and sha(archive_helpers[name])==h:
            data=archive_helpers[name];source='data/raw/a5_e3_results.tar.gz::'+name
        if data is None:
            raise FileNotFoundError('Exact frozen helper unavailable: '+name+' ('+h+')')
        destination=out/name
        if destination.exists() and sha(destination.read_bytes())!=h:
            raise ValueError('Refusing to overwrite different helper: '+str(destination))
        destination.write_bytes(data)
        provenance.append({'name':name,'sha256':h,'source':source})
    (out/'helper_provenance.json').write_text(json.dumps({'status':'PASS','archive_sha256':ARCHIVE_SHA,'helpers':provenance},indent=2)+'\n',encoding='utf-8')
    return out.resolve(),provenance

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'.audit/legacy/helpers')
    args=p.parse_args()
    out,records=prepare(args.output_dir)
    print(f'Prepared {len(records)} unchanged frozen helpers: {out}')
