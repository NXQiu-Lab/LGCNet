"""Server CPU stage: C2DB extxyz -> immutable shared records and sample IDs."""
import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from common import ROOT, digest, sha256, split_ids, write_json


def composition(elements):
    c = Counter(elements)
    g = math.gcd(*c.values())
    return '|'.join('%s:%d' % (e, n//g) for e,n in sorted(c.items()))


def atoms_dict(s):
    return {'lattice_mat': s.lattice.matrix.tolist(),
            'coords': s.cart_coords.tolist(), 'elements': [str(x) for x in s.species],
            'cartesian': True}


def match_structure(s, slab=True):
    """Normalize vacuum ONLY for duplicate matching; graph inputs stay unchanged."""
    import numpy as np
    from pymatgen.core import Structure
    if not slab:
        return s
    a,b,c = s.lattice.matrix
    normal = np.cross(a,b)
    normal /= np.linalg.norm(normal)
    height = np.dot(c,normal)
    if height < 0:
        normal = -normal
        height = -height
    z = np.mod(s.cart_coords @ normal, height)
    order = np.argsort(z)
    ordered = z[order]
    gaps = np.diff(np.r_[ordered,ordered[0]+height])
    start = ordered[(int(gaps.argmax())+1) % len(z)]
    unwrapped = np.mod(z-start,height)
    positions = s.cart_coords.copy()
    positions += (unwrapped + 10 - positions @ normal)[:,None]*normal
    lattice = np.array([a,b,normal*(float(unwrapped.max())+20)])
    return Structure(lattice,s.species,positions,coords_are_cartesian=True)


def slab_geometry(s):
    import numpy as np
    a,b,c=s.lattice.matrix
    normal=np.cross(a,b); normal/=np.linalg.norm(normal)
    height=abs(float(np.dot(c,normal)))
    z=np.sort(np.mod(s.cart_coords@normal,height))
    gap=float(np.diff(np.r_[z,z[0]+height]).max())
    return {'normal_cell_height_A':height,'largest_normal_empty_gap_A':gap,
            'cell_height_within_PRISM_15A_cutoff':height<=15.000001}


def external_structures(root):
    """Use external identities/compositions/structures ONLY, never energy labels."""
    from pymatgen.core import Structure, Composition
    items = []
    for domain,name,folder,id_col,formula_col,expected in (
        ('max','MAX_DFT.csv','MAX_cif','material','Target',15),
        ('mxene','MXene.csv','all_cif','index','formula',600)):
        table = root/name
        with table.open(encoding='utf-8-sig',newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=expected or len({r[id_col] for r in rows})!=expected:
            raise ValueError('External ID count mismatch: '+str(table))
        files = list((root/folder).glob('*.cif'))
        lookup = {p.stem if domain=='max' else p.stem.split('_',1)[0]: p for p in files}
        if len(files)!=expected or len(lookup)!=expected or set(lookup)!={r[id_col] for r in rows}:
            raise ValueError('External CIF mapping mismatch: '+folder)
        for row in rows:
            p=lookup[row[id_col]]
            s=Structure.from_file(str(p))
            if not s.is_ordered or s.composition.reduced_composition != Composition(row[formula_col]).reduced_composition:
                raise ValueError('External formula/structure mismatch: '+str(p))
            elements=[str(x) for x in s.species]
            items.append({'id':domain+':'+p.stem,'composition':composition(elements),
                          'structure':match_structure(s,domain=='mxene'),
                          'file':p.relative_to(root).as_posix(),'sha256':sha256(p)})
    return items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--external',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split-seed',type=int,default=123)
    parser.add_argument('--split-strategy',choices=['random','composition'],default='random')
    parser.add_argument('--include-intercalated',action='store_true')
    args=parser.parse_args()
    if sys.platform=='win32':
        raise RuntimeError('Run data preparation on the server; no local dataset copies')
    if args.output.exists():
        raise FileExistsError('Prepared version already exists; use a new --output: '+str(args.output))
    from ase.io import read
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.analysis.structure_matcher import StructureMatcher
    import numpy as np
    start=time.perf_counter()
    files=sorted(args.source.rglob('data.json'))
    if not files:
        raise FileNotFoundError('No data.json found under '+str(args.source))
    external=external_structures(args.external)
    by_comp=defaultdict(list)
    for r in external:
        by_comp[r['composition']].append(r)
    matcher=StructureMatcher(ltol=0.2,stol=0.3,angle_tol=5,primitive_cell=True,
                             scale=False,attempt_supercell=True)
    raw_hashes=[]; exclusions=[]; candidates=[]; seen=set()
    for index,p in enumerate(files):
        q=p.with_name('structure.xyz')
        fingerprint={'json':p.relative_to(args.source).as_posix(),'json_sha256':sha256(p),
                     'xyz_sha256':sha256(q) if q.is_file() else None}
        raw_hashes.append(fingerprint)
        try:
            d=json.loads(p.read_text(encoding='utf-8'))
            uid=str(d['uid'])
            if not uid or uid in seen:
                raise RuntimeError('Duplicate/empty UID: '+uid)
            seen.add(uid)
            if isinstance(d.get('hform'),bool) or not isinstance(d.get('hform'),(int,float)) or not math.isfinite(d['hform']):
                raise ValueError('Missing/nonfinite numeric hform')
            if d.get('label')=='Americo23_ic' and not args.include_intercalated:
                exclusions.append({'id':uid,'reason':'intercalated_source_label'});continue
            # Reading only elements/cell/positions: energy/forces/magnetism are never model inputs.
            a=read(str(q),format='extxyz')
            if tuple(a.pbc)!=(True,True,False):
                raise ValueError('Expected C2DB T T F PBC')
            if len(a)==0 or not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all() or abs(np.linalg.det(a.cell.array))<1e-8:
                raise ValueError('Invalid structure')
            s=AseAtomsAdaptor.get_structure(a)
            if not s.is_ordered:
                raise ValueError('Partial occupancies unsupported')
            geometry=slab_geometry(s)
            if geometry['largest_normal_empty_gap_A']<=5.0:
                raise ValueError('Vacuum gap <= 5 A: unsafe for unchanged periodic atom graphs')
            row={'id':uid,'hform':float(d['hform']),'atoms':atoms_dict(s),
                 'composition':composition(a.get_chemical_symbols()),'natoms':len(a),
                 'source_label':d.get('label'),'dyn_stab':d.get('dyn_stab'),
                 'input_pbc':[True,True,False],'source_files':fingerprint,'geometry':geometry}
            candidates.append((row,match_structure(s)))
        except (ValueError,KeyError,TypeError,OSError) as e:
            exclusions.append({'file':fingerprint['json'],'reason':'invalid_record','detail':str(e)})
        if (index+1)%1000==0:
            print('Parsed',index+1,'/',len(files),flush=True)
    retained=defaultdict(list);records=[]
    for index,(row,s) in enumerate(sorted(candidates,key=lambda x:x[0]['id'])):
        related=by_comp[row['composition']]
        overlap=next((r['id'] for r in related if matcher.fit(s,r['structure'])),None)
        if overlap:
            exclusions.append({'id':row['id'],'reason':'external_structure_overlap','external_id':overlap});continue
        duplicate=next((r for r,t in retained[row['composition']] if matcher.fit(s,t)),None)
        if duplicate is not None:
            exclusions.append({'id':row['id'],'reason':'source_structure_duplicate',
                               'retained_id':duplicate['id'],
                               'hform_difference_eV_per_atom':row['hform']-duplicate['hform']});continue
        retained[row['composition']].append((row,s));records.append(row)
        if (index+1)%1000==0:
            print('Matched',index+1,'/',len(candidates),flush=True)
    splits=split_ids(records,args.split_seed,args.split_strategy)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'records.json',records)
    write_json(args.output/'exclusions.json',exclusions)
    write_json(args.output/'source_files.json',raw_hashes)
    manifest={'schema':1,'target':'hform','unit':'eV/atom','source_root':str(args.source.resolve()),
              'source_bundle_sha256':digest(raw_hashes),'raw_records':len(files),'included_records':len(records),
              'records_sha256':sha256(args.output/'records.json'),
              'exclusions_sha256':sha256(args.output/'exclusions.json'),
              'include_intercalated':args.include_intercalated,'split_seed':args.split_seed,
              'split_strategy':args.split_strategy,'split_counts':{k:len(v) for k,v in splits.items()},
              'split_algorithm':'sorted UID; Python random.Random(seed).shuffle; floor 10% val/test; grouped mode splits whole composition groups',
              'splits':splits,'source_target_summary':{'min':min(r['hform'] for r in records),
              'max':max(r['hform'] for r in records)},'exclusion_counts':dict(Counter(r['reason'] for r in exclusions)),
              'external_structures':[ {k:v for k,v in r.items() if k!='structure'} for r in external],
              'own_energy_labels_used':False,
              'matching':{'ltol':0.2,'stol':0.3,'angle_tol':5,'scale':False,'attempt_supercell':True,
                          'slab_vacuum_normalization_for_matching_only_A':20},
              'graph_representation':'original cell/coordinates; original model 3D periodic slab graphs',
              'geometry_summary':{'minimum_normal_empty_gap_A':min(r['geometry']['largest_normal_empty_gap_A'] for r in records),
                  'PRISM_cell_cutoff_boundary_count':sum(r['geometry']['cell_height_within_PRISM_15A_cutoff'] for r in records)},
              'prepare_code_sha256':sha256(__file__),'elapsed_seconds':time.perf_counter()-start}
    write_json(args.output/'manifest.json',manifest)
    for name,ids in splits.items():
        (args.output/(name+'_ids.txt')).write_text('\n'.join(ids)+'\n',encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ['raw_records','included_records','split_counts','exclusion_counts']},indent=2))


if __name__=='__main__':
    main()
