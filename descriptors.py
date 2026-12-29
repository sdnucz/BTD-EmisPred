"""Original project graph and descriptor formulas used in M71."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, Crippen, Descriptors, rdMolDescriptors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
queries={'NSN': '[#7]~[#16,#34]~[#7]', 'Ar3N': 'c-N(-c)-c', 'Ar2N': 'c-N-c', 'arylOR': 'c-O-[#6]', 'vinylene': 'c-C=C-c', 'alkyne': 'c-C#C-c', 'thiopheneS': '[s;r5]', 'azaarene': '[n;r6]', 'aromaticSe': '[se]', 'arylCN': 'c-C#N', 'carbonylC': '[C;X3]=O', 'ring_link': '[a]-!@[a]', 'fused_a': '[a;R2,R3]', 'arom5': '[a;r5]', 'chargedN': '[#7;+1]', 'boron': '[#5]'}


# NIRII_fusion_20261218/fusion.py
def extra(sm):
    m=Chem.MolFromSmiles(sm)
    # Connected components in the graph of conjugated/aromatic bonds.
    links={a.GetIdx():set() for a in m.GetAtoms()}
    for b in m.GetBonds():
        if b.GetIsConjugated() or b.GetIsAromatic():
            i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            links[i].add(j)
            links[j].add(i)
    comps=[]
    while links:
        i=next(iter(links))
        todo={i}
        seen=set()
        while todo:
            j=todo.pop()
            if j in seen:continue
            seen.add(j)
            todo.update(links.pop(j)-seen)
        if len(seen)>1:comps.append(seen)
    z=[a.GetAtomicNum() for a in m.GetAtoms()]
    return np.r_[gen.GetCountFingerprintAsNumPy(m),[max(map(len,comps),default=0),
        sum(map(len,comps)),len(comps),sum(a.GetIsAromatic() for a in m.GetAtoms()),
        rdMolDescriptors.CalcNumAromaticRings(m),rdMolDescriptors.CalcNumRotatableBonds(m),
        rdMolDescriptors.CalcFractionCSP3(m),rdMolDescriptors.CalcTPSA(m),Crippen.MolLogP(m),
        Descriptors.MolWt(m),Chem.GetFormalCharge(m),z.count(16),z.count(34),z.count(7),z.count(8)]]


# NIRII_model_features_20261218/run.py
def top(m):
    graph=np.zeros((m.GetNumAtoms(),)*2)
    for b in m.GetBonds():
        if b.GetIsConjugated() or b.GetIsAromatic():
            i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            graph[i,j]=graph[j,i]=1
    dist=shortest_path(csr_matrix(graph),directed=False,unweighted=True)
    mask=np.isfinite(dist)
    idx=mask[mask.sum(1).argmax()] & (graph.sum(1)>0)
    degree=graph.sum(1)[idx]
    z=np.array([a.GetAtomicNum() for a in m.GetAtoms()])
    def span(u,v):return dist[mask & u[:,None] & v[None,:]].max(initial=0)
    ns=np.isin(z,[16,34])
    return dict(pi_span=span(idx,idx),pi_fraction=idx.mean(),pi_branch=sum(degree>=3),
        pi_end=sum(degree==1),pi_cycle_rank=degree.sum()/2-len(degree)+int(idx.any()),
        pi_N=sum(idx&(z==7)),pi_S_Se=sum(idx&ns),pi_O=sum(idx&(z==8)),
        N_span=span(z==7,z==7),N_S_span=span(z==7,ns),S_span=span(ns,ns),
        ring5=sum(len(r)==5 for r in m.GetRingInfo().AtomRings()),ring6=sum(len(r)==6 for r in m.GetRingInfo().AtomRings()))


# NIRII_algorithm_features_20261218/build.py
def topo(m):
    atoms=list(m.GetAtoms())
    A=np.zeros((len(atoms),len(atoms)))
    for b in m.GetBonds():
        if b.GetIsConjugated() or b.GetIsAromatic():
            i,k=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
            A[i,k]=A[k,i]=1
    n,lab=connected_components(A,directed=False)
    dist=shortest_path(A,directed=False,unweighted=True)
    hit=A.sum(1)>0
    core=np.bincount(lab[hit])
    return [sum(hit),hit.mean(),len(core.nonzero()[0]),core.max(initial=0),dist[np.isfinite(dist)].max(),sum(A.sum(1)>2),sum(a.GetIsAromatic() for a in atoms),sum(a.GetAtomicNum()==34 for a in atoms),sum(a.GetAtomicNum()==16 for a in atoms)]


# NIRII_iterate_20261218/graph.py
def graph(s):
    m=Chem.MolFromSmiles(s)
    atoms=list(m.GetAtoms())
    Z=np.array([a.GetAtomicNum() for a in atoms])
    rings=[set(r) for r in m.GetRingInfo().AtomRings()]
    def ring(q):return [r for r in rings if sorted(Z[list(r)])==sorted(q)]
    ns=ring([6,6,7,7,16])+ring([6,6,7,7,34])
    benz=ring([6]*6)
    thio=ring([6]*4+[16])+ring([6]*4+[34])
    ad=[set(a.GetIdx() for a in x.GetNeighbors()) for x in atoms]
    cen=[r for r in benz if any(len(r&t)>=2 for t in ns)]
    root=set().union(*ns,*cen)
    shared=max([sum(len(r&t)>=2 for t in ns) for r in cen]+[0])
    d=Chem.GetDistanceMatrix(m)
    dist=d[list(root)].min(0) if root else np.full(len(atoms),100.)
    se=sum(34 in Z[list(t)] for t in ns)
    thi=set().union(*thio)
    fused=set().union(*(t for t in thio if any(len(r&t)>=2 for r in benz)))
    aza=[r for r in rings if len(r)==6 and (Z[list(r)]==7).sum()==2 and any(len(r&t)>=2 for t in cen)]
    BBT=int(shared>=2)
    out=dict(BBT=BBT,Se=se,SeBB=se*BBT,ringN=len(ns),aza=len(aza),core=int(bool(root)))
    def donor(i):
        a=atoms[i]
        return Z[i]==7 and not a.GetIsAromatic() and a.GetFormalCharge()==0 and i not in root and all(m.GetBondBetweenAtoms(i,j).GetBondTypeAsDouble()==1 for j in ad[i]) and any(atoms[j].GetIsAromatic() for j in ad[i])
    N=[i for i in range(len(atoms)) if donor(i)]
    ether=[i for i in range(len(atoms)) if Z[i]==8 and len(ad[i])==2 and any(atoms[j].GetIsAromatic() for j in ad[i])]
    dn=min([dist[i] for i in N]+[15])
    adj=[t for t in thio if min(dist[list(t)])==1]
    links=set().union(*adj)
    alpha=set().union(*(ad[i]&links for i in links if Z[i] in (16,34)))
    direct=sum(bool(ad[i]&alpha) for i in N)
    ox=sum(bool(ad[i]&links) for i in ether)
    mid=sum(bool(ad[i]&links) and dist[i]==3 for i in ether)
    C=sum(Z[j]==6 and not atoms[j].GetIsAromatic() and dist[j]==3 for i in links for j in ad[i]-links)
    t2=sum(min(dist[list(t)])==4 for t in thio)
    out.update(nT=len(adj),fused=sum(bool(t&fused) for t in adj),secondT=t2,N=len(N),donprox=1/(1+dn),direct=direct,ether=ox,proxO=mid,proxC=C,arO=len(ether),vinyl=sum(b.GetBondTypeAsDouble()==2 and not b.IsInRing() and Z[b.GetBeginAtomIdx()]==Z[b.GetEndAtomIdx()]==6 for b in m.GetBonds()))
    out.update({'bb_'+k:BBT*out[k] for k in ['nT','fused','secondT','N','donprox','direct','ether','proxO','proxC','arO','vinyl']})
    for i,a in enumerate(atoms):
        if dist[i]>12 or i in root:continue
        kind='don' if i in N else 'arO' if i in ether else 'thi' if i in thi and Z[i]==6 else ('ar' if a.GetIsAromatic() else '')+str(Z[i])
        k='rad_'+kind+'_'+str(int(dist[i]))
        out[k]=out.get(k,0)+1
    return out


# NIRII_iterate_20261218/paths.py
def features(s):
    m=Chem.MolFromSmiles(s)
    n=m.GetNumAtoms()
    rings=[set(r) for r in m.GetRingInfo().AtomRings()]
    atoms=list(m.GetAtoms());Z=np.array([a.GetAtomicNum() for a in atoms])
    thi=[r for r in rings if sorted(Z[list(r)]) in [[6,6,6,6,16],[6,6,6,6,34]]]
    ns=[r for r in rings if sorted(Z[list(r)]) in [[6,6,7,7,16],[6,6,7,7,34]]]
    root=set().union(*ns,*(r for r in rings if len(r)==6 and all(Z[i]==6 for i in r) and any(len(r&t)==2 for t in ns)))
    if not root:return {}
    adj=[set(a.GetIdx() for a in x.GetNeighbors()) for x in atoms]
    N=[i for i,x in enumerate(atoms) if Z[i]==7 and not x.GetIsAromatic() and x.GetFormalCharge()==0 and i not in root and all(m.GetBondBetweenAtoms(i,j).GetBondTypeAsDouble()==1 for j in adj[i]) and any(atoms[j].GetIsAromatic() for j in adj[i])]
    E=[i for i in range(n) if Z[i]==8 and len(adj[i])==2 and any(atoms[j].GetIsAromatic() for j in adj[i])]
    W=np.zeros((n,n))
    for bond in m.GetBonds():
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        if not (bond.GetIsConjugated() or bond.GetIsAromatic() or (Z[i]==Z[j]==6 and bond.GetBondTypeAsDouble()==2)):continue
        penalty=0.
        if not bond.IsInRing() and bond.GetBondTypeAsDouble()==1 and Z[i]==Z[j]==6:
            heavy=sum(Z[k]==6 and not atoms[k].GetIsAromatic() and atoms[k].GetHybridization()==Chem.HybridizationType.SP3 for k in (adj[i]|adj[j])-{i,j})
            penalty=1+2*heavy
        W[i,j]=W[j,i]=1+penalty
    dist=shortest_path(csr_matrix(W),directed=False,indices=list(root)).min(0)
    r=Chem.GetDistanceMatrix(m)[list(root)].min(0)
    out={}
    for tag,inds in [('N',N),('O',E)]:
        ix=[i for i in inds if np.isfinite(dist[i])]
        if not ix:continue
        out[tag+'short']=max(0,12-min(r[ix]))/8
        out[tag+'path']=max(0,16-min(dist[ix]))/10
        out[tag+'reach']=sum(np.exp((5-dist[ix])/5))/2
        out[tag+'dist']=min(dist[ix])
    near=[t for t in thi if min(r[list(t)])==1]
    far=[t for t in thi if 1<min(r[list(t)])<=5]
    out['bridge']=len(far)/2
    out['bbn']=sum(min(r[list(t)])==1 for t in thi)/2
    out['elink']=sum(len(adj[i]&set().union(*far))>0 for i in E)/4
    out['donorbridge']=sum(any(r[i]<=10 and j in adj[i] for i in N) for t in near for j in t)/2
    # Descriptors for geometric coupling, no energy or wavelength labels.
    for key,ix in [('side',N+E),('donors',N)]:
        for k in [6,10,14]:
            out[key+str(k)]=sum(dist[i]<=k for i in ix)/2
    out['conj']=np.count_nonzero(np.isfinite(dist))
    out['effective']=np.exp(-dist/5).sum()
    return out


# NIRII_lowband_20261218/motif_low.py
def descriptors(s):
 mol=Chem.MolFromSmiles(s)
 z=np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
 atoms=list(mol.GetAtoms());rings=list(map(set,mol.GetRingInfo().AtomRings()))
 het=[r for r in rings if sorted(z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 core=set().union(*het,*(r for r in rings if len(r)==6 and all(z[i]==6 for i in r) and any(len(r&t)==2 for t in het)))
 pi=np.zeros((len(z),len(z)))
 for b in mol.GetBonds():
  if b.GetIsAromatic() or b.GetIsConjugated():
   i=b.GetBeginAtomIdx();j=b.GetEndAtomIdx()
   pi[i,j]=pi[j,i]=1
 if not core:return {}
 d=Chem.GetDistanceMatrix(mol)[list(core)].min(0)
 r=shortest_path(pi,directed=False,unweighted=True,indices=list(core)).min(0)
 conn=np.isfinite(r)
 outside=(r>0)&conn
 ar=np.array([a.GetIsAromatic() for a in atoms])
 branch=np.array([len([j for j in a.GetNeighbors() if j.GetAtomicNum()==6 and j.GetHybridization()==Chem.HybridizationType.SP3]) for a in atoms])
 res={}
 for key,mask in [('donor',(z==7)&~ar),('thiophene',(z==16)|(z==34)),('oxide',z==8),('aryl',(z==6)&ar),('aza',(z==7)&ar),('vinyl',(z==6)&~ar),('branch',branch>0)]:
  w=outside&mask
  res[key+'count']=w.sum()
  res[key+'eff']=np.exp(-r[w]/5).sum()
  res[key+'near']=(w&(r<=4)).sum()
  res[key+'distal']=(w&(r>4)&(r<=9)).sum()
  res[key+'radius']=r[w].max(initial=0)
 hydrophobic=((z==6)&~conn).sum()
 res.update(extent=r[conn].max(),npi=conn.sum(),ncore=len(core),periphery=hydrophobic,branching=np.sum(branch*conn),charge=np.sum([abs(t.GetFormalCharge()) for t in atoms]))
 # Structural interaction between the acceptor family and available paths.
 res['S_chain']=sum(z[i]==16 and d[i]>0 and conn[i] and not any(z[j.GetIdx()]==7 for j in atoms[i].GetNeighbors()) for i in range(len(z)))
 res['crowd']=sum(branch[(r<=4)&outside])
 res['hetero_core']=sum(z[list(core)]!=6)
 res['fused']=sum(any(len(a&b)>=2 and a!=b for b in rings) for a in rings if any(conn[list(a)]))
 return res


# NIRII_lowband_20261218/paths_low.py
def signature(s):
 m0=Chem.MolFromSmiles(s);atoms=list(m0.GetAtoms());z=np.array([a.GetAtomicNum() for a in atoms])
 rings=list(map(set,m0.GetRingInfo().AtomRings()))
 ns=[r for r in rings if sorted(z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 root=set().union(*ns,*(r for r in rings if len(r)==6 and all(z[i]==6 for i in r) and any(len(r&t)>=2 for t in ns)))
 if not root:return {}
 d=Chem.GetDistanceMatrix(m0)[list(root)].min(0)
 # Distinguish fused heterocycles and independently rotatable spacers.
 fused=set(root)
 for _ in range(len(rings)):
  more=set().union(*(r for r in rings if len(fused&r)>=2))
  if more<=fused:break
  fused.update(more)
 ext=fused-root
 sulfur=[r for r in rings if sorted(z[list(r)]) in ([6,6,6,6,16],[6,6,6,6,34]) and min(d[list(r)])>=1]
 pi=[r for r in rings if all(atoms[i].GetIsAromatic() for i in r)]
 locked=sum(any(len(r&t)==2 and t!=r for t in rings) for r in sulfur)
 hetero=sum(z[i]!=6 for i in ext)
 nN=sum(z[i]==7 for i in ext)
 donors=sum(a.GetAtomicNum()==7 and not a.GetIsAromatic() and a.GetFormalCharge()==0 and a.GetIdx() not in root and any(t.GetIsAromatic() for t in a.GetNeighbors()) and all(b.GetBondTypeAsDouble()==1 for b in a.GetBonds()) for a in atoms)
 eth=sum(z[a.GetIdx()]==8 and any(t.GetIsAromatic() and d[t.GetIdx()]<=4 for t in a.GetNeighbors()) for a in atoms)
 withdraw=sum(a.GetAtomicNum() in [9,17,35,53] and any(t.GetIsAromatic() for t in a.GetNeighbors()) for a in atoms)+len(m0.GetSubstructMatches(Chem.MolFromSmarts('c-C#N')))
 rot=sum(b.GetIsConjugated() and not b.IsInRing() and b.GetBondTypeAsDouble()==1 for b in m0.GetBonds())
 charge=sum(abs(a.GetFormalCharge()) for a in atoms)
 remoteS=sum(min(d[list(r)])>4 for r in sulfur)
 nearS=len(sulfur)-remoteS
 return dict(arms=len(sulfur),locked=locked,far=remoteS,near=nearS,nN=nN,hetero=hetero,extended=len(ext),pi=len(pi),donors=donors,rot=rot,ether=eth,charge=charge,withdraw=withdraw)

def add(frame,z,g,h):
 non=(1-g.BBT)*(1-g.aza)
 aza=g.aza.clip(0,1);d=z.donors.clip(0,2)/2
 t=z.arms.clip(0,6)/2;bb=g.BBT
 near=g.proxC.clip(0,2)/2
 planar=z.locked.clip(0,6)/2
 branch=(g.direct>0).astype(float)
 inputs=dict(simple_donor=non*d,simple_plain=non*(1-d),hetero=aza,thio=g.secondT.clip(0,2)/2,short=branch,
    extends=aza*z.extended.clip(0,20)/10,donor_crowd=bb*d*near,weak=bb*(1-d)*near,extra_thio=bb*np.maximum(t-1,0),free_thio=bb*np.maximum(t-1,0)*(1-near),
    locked=planar,aza_amine=aza*d,aza_plain=aza*(1-d),fusedN=aza*z.nN,acceptorN=z.nN,acceptorHet=z.hetero,bridge_length=t,aryl=z.pi,rotors=z.rot,spacer=z.far,polar=z.charge.clip(0,2),oxygen=z.ether,EWG=z.withdraw.clip(0,2),bonded=h.bridge)
 return pd.concat([frame.reset_index(drop=True),pd.DataFrame(inputs).add_prefix('Z_')],axis=1)


# NIRII_lowband_20261218/electronics.py
def bridge(s):
 mol=Chem.MolFromSmiles(s)
 atoms=list(mol.GetAtoms())
 z=np.array([x.GetAtomicNum() for x in atoms]);rings=list(map(set,mol.GetRingInfo().AtomRings()))
 hetero=[r for r in rings if sorted(z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 root=set().union(*hetero,*(r for r in rings if len(r)==6 and all(z[i]==6 for i in r) and any(len(r&t)>=2 for t in hetero)))
 if not root:return np.zeros(12)
 d=Chem.GetDistanceMatrix(mol)[list(root)].min(0)
 sulfur=[r for r in rings if sorted(z[list(r)]) in ([6,6,6,6,16],[6,6,6,6,34]) and min(d[list(r)])==1]
 adj=[{j.GetIdx() for j in a.GetNeighbors()} for a in atoms]
 side=np.zeros(12)
 for r in sulfur:
  # Backbone fusion, ring electronics and crowding on either side of the thiophene
  alphas=set().union(*(adj[i] for i in r if z[i] in (16,34)))&r
  for j in r-alphas:
   if z[j]!=6:continue
   for k in adj[j]-r:
    side[0 if d[j]<=2 else 1]+=int(z[k]==8)
    if z[k]==6 and not atoms[k].GetIsAromatic():
     side[2 if d[j]<=2 else 3]+=1
     side[4]+=int(any(len(adj[i])>2 for i in adj[k]-r) or len(adj[k])>2)
    if z[k] in (7,8,16,34) and atoms[k].IsInRing():side[5]+=1
    side[6]+=int(atoms[k].GetIsAromatic())
  for i in alphas:
   for j in adj[i]-r-root:
    side[7]+=int(z[j]==7)
    side[8]+=int(any(z[k] in (16,34) and atoms[k].IsInRing() for k in adj[j]))
    side[9]+=int(any(z[k]==8 for k in adj[j]))
 side[10]=sum(z[i]==34 for i in root)
 side[11]=sum(1 for j in atoms if j.GetIsAromatic() and j.GetAtomicNum()==7 and len(j.GetNeighbors())==3 and d[j.GetIdx()]<6)
 return side

def augment(p,smiles):
 a=np.array([bridge(s) for s in smiles])
 b=pd.DataFrame(a,index=p.index,columns=['Oprox','Odist','Cprox','Cdist','branch','condensed','aryl','amine','bithio','ortho','Se','ringN'])
 b['dC']=b.Cprox-b.Cdist
 b['dO']=b.Oprox-b.Odist
 b['extension']=b.bithio*(1-.5*b.Cprox)
 b['steric']=b.Cprox*(1-.5*b.condensed)
 b['rigid']=b.condensed+b.aryl+b.ringN
 return pd.concat([p,b.add_prefix('B_')],axis=1)


# NIRII_lowband_20261218/verified/spacing.py
def spacing(s):
 mol=Chem.MolFromSmiles(s)
 atoms=list(mol.GetAtoms());z=np.array([a.GetAtomicNum() for a in atoms])
 rings=list(map(set,mol.GetRingInfo().AtomRings()))
 ns=[r for r in rings if sorted(z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 root=set().union(*ns,*(r for r in rings if len(r)==6 and all(z[i]==6 for i in r) and any(len(r&t)>=2 for t in ns)))
 if not root:return np.zeros(12)
 dist=Chem.GetDistanceMatrix(mol)[list(root)].min(0)
 thi=[r for r in rings if sorted(z[list(r)]) in ([6,6,6,6,16],[6,6,6,6,34]) and min(dist[list(r)])==1]
 adj=[{n.GetIdx() for n in a.GetNeighbors()} for a in atoms]
 v=np.zeros(12)
 # Steric contacts across conjugated single bonds, exempting fused rings.
 cost=np.zeros((len(z),len(z)))
 for b in mol.GetBonds():
  i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
  if not b.GetIsConjugated():continue
  if dist[i]>dist[j]:i,j=j,i
  barrier=0.
  if not b.IsInRing() and b.GetBondTypeAsDouble()==1:
   for left,right in [(i,j),(j,i)]:
    for t in adj[left]-{right}:
     if z[t]!=6 or not atoms[t].GetIsAromatic():continue
     for k in adj[t]-{left}:
      if atoms[k].GetIsAromatic():continue
      barrier+=1. if z[k]==6 else .4
   v[0 if i in root else 1]+=barrier/(1+dist[i]/5)
  cost[i,j]=cost[j,i]=.13+barrier
 D=shortest_path(cost,directed=False,indices=sorted(root)).min(0)
 v[2]=np.exp(-D[dist>0]).sum()
 v[3]=sum(np.exp(-D[i]) for i in np.where((z==7)&(dist>0))[0])
 v[4]=sum(np.exp(-D[i]) for i in np.where(((z==16)|(z==34))&(dist>0))[0])
 for r in thi:
  v[5]+=sum(any(z[k]==8 for k in adj[j]) for j in r)
  v[6]+=int(any(len(t&r)==2 and sum(z[i]==8 for i in t)==2 for t in rings))
  v[7]+=int(any(len(t&r)==2 and any(z[i]==7 for i in t) for t in rings))
  v[8]+=int(any(len(t&r)==2 and all(z[i]==6 for i in t) for t in rings))
  for j in r:
   for k in adj[j]-r-root:
    if not atoms[k].IsInRing() and z[k]==6 and atoms[k].GetHybridization()==Chem.HybridizationType.SP3:v[9 if dist[j]==2 else 10]+=1
 v[11]=sum(1 for a in atoms if a.GetAtomicNum()==7 and not a.GetIsAromatic() and a.GetIdx() not in root and any(j.GetIsAromatic() for j in a.GetNeighbors()) and any(not j.GetIsAromatic() for j in a.GetNeighbors()))
 return v

def enrich(p,smiles):
 a=np.array([spacing(s) for s in smiles]);b=pd.DataFrame(a,index=p.index,columns='core distal through N S O locked Nf Cf prox far alkyl'.split())
 bb=(1-p.Z_hetero)*(1-p.Z_simple_donor-p.Z_simple_plain)
 b['gap']=b.far-b.prox
 b['free']=p.Z_thio*(1-.5*b.prox)*(1-.5*b.locked)
 b['flex']=b.O-2*b.locked
 b['aza']=p.Z_hetero*(b.far+b.Nf+b.Cf)
 b['Ocore']=bb*b.O
 b['push']=bb*(b.far-b.prox)
 b['bulk']=p.Z_thio*b.prox
 b['distorted']=bb*b.prox*(1-.5*p.B_condensed.clip(0,2))
 b['annulated']=b.Nf+b.Cf
 b['open']=b.far+b.Nf+b.Cf
 b['OSe']=b.O*(1-p.B_Se.clip(0,1))
 return pd.concat([p,b.add_prefix('W_')],axis=1)


# NIRII_lowband_20261218/verified/spectral.py
def graph_spectrum(s):
 mol=Chem.MolFromSmiles(s)
 atoms=list(mol.GetAtoms())
 Z=np.array([a.GetAtomicNum() for a in atoms])
 adj=[{j.GetIdx() for j in a.GetNeighbors()} for a in atoms]
 rings=list(map(set,mol.GetRingInfo().AtomRings()))
 ns=[r for r in rings if sorted(Z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 root=set().union(*ns,*(r for r in rings if len(r)==6 and all(Z[i]==6 for i in r) and any(len(r&t)>=2 for t in ns)))
 if not root:return np.full(36,np.nan)
 pi=np.zeros((len(Z),len(Z)));rot=np.zeros_like(pi);barrier=rot.copy()
 for b in mol.GetBonds():
  if not (b.GetIsConjugated() or b.GetIsAromatic()):continue
  i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
  pi[i,j]=pi[j,i]=1.
  if not b.IsInRing() and b.GetBondTypeAsDouble()==1:
   rot[i,j]=rot[j,i]=1
   v=sum(Z[t]==6 and len(adj[t])>=3 for r,k in [(i,j),(j,i)] for t in adj[r]-{k})
   barrier[i,j]=barrier[j,i]=v
 _,lab=connected_components(pi,directed=False)
 ix=np.where(lab==lab[min(root)])[0]
 if len(ix)<7:return np.full(36,np.nan)
 sub=np.ix_(ix,ix)
 x=Z[ix]
 core=np.isin(ix,list(root))
 pair=np.array([(Z[i] in [8,16,34] or (Z[i]==7 and len(adj[i])+atoms[i].GetTotalNumHs()>=3)) and atoms[i].GetFormalCharge()<=0 for i in ix])
 electrons=len(ix)+sum(pair)-sum(atoms[i].GetFormalCharge() for i in ix)
 n=electrons//2
 if n<2 or n>=len(ix)-1:return np.full(36,np.nan)
 # Dimensionless spectral features, no conversion to eV or nm.
 diag=np.select([x==7,x==8,x==16,x==34],[-.55,-1.2,-.65,-.45],default=0.)-.4*pair
 alpha=np.select([x==8,x==16,x==34],[.9,.85,.8],default=1.)
 out=[]
 for free,penalty in [(1.,0),(.9,.25),(.75,.60)]:
  H=np.diag(diag)-(pi[sub]*free**rot[sub]*np.exp(-penalty*barrier[sub]))*alpha[None,:]*alpha[:,None]
  e,U=np.linalg.eigh(H)
  h=U[:,n-1]**2;l=U[:,n]**2
  bond=(U[:,:n]@U[:,:n].T)*rot[sub]
  out.extend([e[n]-e[n-1],e[n-1],e[n],e[n+1]-e[n],e[n-1]-e[n-2],h[core].sum(),l[core].sum(),h@h,l@l,np.sqrt(h*l).sum(),np.sum(abs(bond[core])),np.sum(bond*bond)])
 return np.array(out)


# NIRII_pair_response_20261219/electronic.py
def rootatoms(mol):
 z=[a.GetAtomicNum() for a in mol.GetAtoms()]
 rings=[set(r) for r in mol.GetRingInfo().AtomRings()]
 het=[r for r in rings if sorted(z[i] for i in r) in ([6,6,7,7,16],[6,6,7,7,34])]
 root=set().union(*het,*(r for r in rings if len(r)==6 and all(z[i]==6 for i in r) and any(len(r&t)>=2 for t in het)))
 return root


# NIRII_pair_response_20261219/local.py
def describe(s):
 x=Chem.MolFromSmiles(s)
 z=np.array([a.GetAtomicNum() for a in x.GetAtoms()])
 n=len(z);root=rootatoms(x)
 if not root:return {}
 rings=[set(r) for r in x.GetRingInfo().AtomRings()]
 A=Chem.GetAdjacencyMatrix(x)
 pi=np.zeros_like(A)
 for bond in x.GetBonds():
  if bond.GetIsConjugated() or bond.GetIsAromatic():
   i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();pi[i,j]=pi[j,i]=1
 d=Chem.GetDistanceMatrix(x)[list(root)].min(0)
 path=shortest_path(pi,directed=False,unweighted=True)[list(root)].min(0)
 atoms=list(x.GetAtoms())
 donors=[i for i,a in enumerate(atoms) if i not in root and z[i]==7 and a.GetDegree()==3 and a.GetFormalCharge()==0 and pi[i].sum()>=2]
 heavy=np.array([a.GetDegree() for a in atoms])
 fused=[r for r in rings if len(r)==5 and sorted(z[list(r)]) in ([6,6,7,7,16],[6,6,7,7,34])]
 bbt=sum(any(len(t.intersection(u))>=2 for u in fused if u!=r) for r in fused for t in rings if len(t)==6 and len(t&r)==2)
 thiol=[r for r in rings if len(r)==5 and sorted(z[list(r)]) in ([6,6,6,6,16],[6,6,6,6,34])]
 near=[r for r in thiol if min(d[list(r)])<=2]
 cn=np.isfinite(path)
 sp3=np.array([a.GetHybridization()==Chem.HybridizationType.SP3 and a.GetAtomicNum()==6 for a in atoms])
 r=dict(core_count=len(fused),twin=bbt,annulated=sum(bool(r&root) for r in rings),selenium=sum(z[list(root)]==34),azafused=sum(z[list(root)]==7)-2*len(fused),bridge_count=len(near),
        fused_bridge=sum(sum(len(a&t)>=2 for t in rings if t!=a) for a in near),donor_count=len(donors),donor_conj=cn[donors].sum(),donor_min=min(d[donors],default=0),
        donor_lag=sum(np.exp(-path[donors]/6)),pi_span=path[cn].max(),pi_total=sum(cn),pi_near=sum(cn&(path>0)&(path<=5)),pi_far=sum(cn&(path>5)),branch_pi=sum(cn&(pi.sum(1)>=3)&(d>0)&(d<=5)),oxygen=sum((z==8)&cn),sulfur=sum(np.isin(z,[16,34])&cn&(d>0)),halogen=sum(np.isin(z,[9,17,35,53])&(d<=6)),prox_alkyl=sum(sp3&(d<=5)),branch_near=sum(sp3&(heavy>=3)&(d<=6)),shield=sum(sp3*np.exp(-d/2)),branch_far=sum(sp3&(heavy>=3)&(d>6)),far_chains=sum(sp3&(d>6)))
 bonds=[]
 for b in x.GetBonds():
  if not b.GetIsConjugated() or b.IsInRing() or b.GetBondTypeAsDouble()!=1.:continue
  i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
  if min(d[i],d[j])>5 or not cn[i]:continue
  side=[k for a in [i,j] for k in np.where(A[a])[0] if k not in (i,j)]
  bonds.append([min(d[i],d[j]),sum(heavy[side]>=3),sum(z[side]==16),sum((A[side]@sp3)>0)])
 b=np.array(bonds).reshape(-1,4)
 r.update(joint=len(b),clash=sum(b[:,1]),substituted=sum(b[:,3]),prox_clash=sum((b[:,1]+b[:,3])/(1+b[:,0])),free=sum(b[:,1]==0),s_adjacent=sum(b[:,2]))
 return r
