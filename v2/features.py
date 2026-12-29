"""Convert canonicalized structures and project solvent labels to ordered M71 columns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Fragments
import descriptors as d

HOME = Path(__file__).resolve().parent
NAMES = np.array(json.loads((HOME / 'columns.json').read_text()))
SOLVENT = pd.read_csv(HOME / 'solvent.csv').set_index('Solvent')
PATTERNS = {k: Chem.MolFromSmarts(s) for k,s in d.queries.items()}
FRAGS = dict(Fragments.fns)

def canonical(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f'无法解析 SMILES {smiles!r}')
    return Chem.MolToSmiles(mol)

def structural(smiles):
    """Compute once per distinct structure. Preserve the original column order."""
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    def frame(fn, columns=None):
        return pd.DataFrame([fn(s) for s in smiles], columns=columns)
    def names(prefix):
        return [s.split('__',1)[1] for s in NAMES if s.startswith(prefix+'__')]
    pieces = [
        pd.DataFrame(np.stack([d.gen.GetFingerprintAsNumPy(m) for m in mols]), columns=NAMES[:2048]),
        pd.DataFrame([{k: FRAGS[k.replace('Frag_', 'fr_')](m) for k in NAMES[2048:2063]} for m in mols]),
    ]
    def append(prefix, table):
        pieces.append(table.reindex(columns=names(prefix)).add_prefix(prefix+'__'))
    append('phys',frame(lambda s:d.extra(s)[2048:],names('phys')))
    append('top',pd.DataFrame([d.top(m) for m in mols]))
    append('smarts',pd.DataFrame([{k:len(m.GetSubstructMatches(q)) for k,q in PATTERNS.items()} for m in mols]))
    append('frag',pd.DataFrame([{k:FRAGS[k](m) for k in names('frag')} for m in mols]))
    append('topo9',pd.DataFrame([d.topo(m) for m in mols], columns=names('topo9')))
    g = frame(d.graph).reindex(columns=names('graph')+names('bb')+names('rad')).fillna(0)
    for key in ['graph','bb','rad']:
        append(key,g)
    paths = frame(d.features,names('path')).fillna(0)
    append('path',paths)
    append('mot45',frame(d.descriptors,names('mot45')).fillna(0))
    keys = 'arms locked far near nN hetero extended pi donors rot ether charge withdraw'.split()
    sign = frame(d.signature,keys).fillna(0)
    added = d.add(pd.DataFrame(index=g.index),sign,g,paths)
    added = d.enrich(d.augment(added,smiles),smiles)
    for key in ['Z','B','W']:
        append(key,added)
    append('spec',frame(d.graph_spectrum,names('spec')))
    append('local',frame(d.describe,names('local')))
    result = pd.concat(pieces,axis=1)
    np.testing.assert_array_equal(result.columns,NAMES[:2540])
    return result.to_numpy(float)

def matrix(table):
    if table.empty or not {'SMILES','Solvent'}.issubset(table.columns):
        raise ValueError('请提供非空的 SMILES 和 Solvent 列。')
    sv = table.Solvent.astype('string').str.strip().str.upper()
    if not sv.isin(SOLVENT.index).all():
        raise ValueError('存在未知介质。请使用 solvent.csv 中的标签。')
    sm = table.SMILES.map(canonical)
    ids, unique = pd.factorize(sm)
    x = structural(unique)[ids]
    solvents = SOLVENT.loc[sv,NAMES[-5:]].to_numpy(float)
    result = np.column_stack([x,solvents])
    assert not np.isinf(result).any()
    return result, sm.to_numpy()
