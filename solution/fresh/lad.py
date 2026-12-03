import numpy as np
from scipy.optimize import linprog
def lad_simplex(X,y,sw=None):
    """min sum sw*|Xw-y| s.t. w>=0, sum w=1 (LP)."""
    ok=~np.isnan(X).any(1)&~np.isnan(y); X=X[ok]; y=y[ok]
    n,p=X.shape; sw=np.ones(n) if sw is None else sw[ok]
    # vars: w(p), u(n), v(n): Xw - y = u - v
    c=np.r_[np.zeros(p),sw,sw]
    Aeq=np.zeros((n+1,p+2*n)); Aeq[:n,:p]=X; Aeq[:n,p:p+n]=-np.eye(n); Aeq[:n,p+n:]=np.eye(n)
    Aeq[n,:p]=1; beq=np.r_[y,1]
    from scipy.sparse import csr_matrix, hstack, vstack, identity
    A=vstack([hstack([csr_matrix(X),-identity(n),identity(n)]),csr_matrix(np.r_[np.ones(p),np.zeros(2*n)])])
    r=linprog(c,A_eq=A,b_eq=beq,bounds=[(0,None)]*(p+2*n),method='highs')
    return r.x[:p]
