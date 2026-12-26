"""Cache upstream WiFo-2 CE geometry and apply its linear map on the GPU."""
from functools import lru_cache
import numpy as np
from scipy.spatial import Delaunay,cKDTree
import torch

@lru_cache(None)
def interpolation(t,h,w):
    def grid(dt,dw):
        return np.stack(np.meshgrid(np.arange(0,t,dt),np.arange(h),np.arange(0,w,dw),
                                    indexing="ij"),-1).reshape(-1,3).astype(float)
    src,dst=grid(4,12),grid(1,1)
    tri=Delaunay(src,qhull_options="QJ")
    k=tri.find_simplex(dst)
    out=k<0
    _,near=cKDTree(src).query(dst[out])
    k[out]=np.maximum(0,tri.vertex_to_simplex[near])
    trans=tri.transform[k]
    a=np.einsum("nij,nj->ni",trans[:,:3,:],dst-trans[:,3,:])
    coeff=np.column_stack((a,1-a.sum(1)))
    indices=tri.simplices[k].copy()
    bad=~np.isfinite(coeff).all(1)
    assert not (bad&~out).any()
    indices[bad]=near[bad[out],None]
    coeff[bad]=[1,0,0,0]
    ids=torch.as_tensor(indices,dtype=torch.long,device="cuda")
    wt=torch.as_tensor(coeff,dtype=torch.float32,device="cuda")
    def apply(x):
        z=x.flatten(2).float()[:,:,ids]
        return (z*wt).sum(-1).reshape(len(x),2,t,h,w).to(x.dtype)
    return apply
