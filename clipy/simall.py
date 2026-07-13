from . import *

from . import lkl
from .spline import natural_cubic_coeffs

class simall_lkl(lkl._clik_cmb):

  def __init__(self,lkl,**options):
    super().__init__(lkl,**options)

    if self.has_cl[1]:
      self.nstepsEE = lkl["nstepsEE"]
      self.stepEE = lkl["stepEE"]
      self.probEE = jnp.reshape(jnp.array(lkl["probEE"],dtype=jnp64),(self.nell,self.nstepsEE))
      self.coeffEE = jnp.asarray(natural_cubic_coeffs(nm.asarray(self.probEE)),dtype=jnp64)
    if self.has_cl[2]:
      self.nstepsBB = lkl["nstepsBB"]
      self.stepBB = lkl["stepBB"]
      self.probBB = jnp.reshape(jnp.array(lkl["probBB"],dtype=jnp64),(self.nell,self.nstepsBB))
      self.coeffBB = jnp.asarray(natural_cubic_coeffs(nm.asarray(self.probBB)),dtype=jnp64)
    if self.has_cl[3]:
      self.nstepsTE = lkl["nstepsTE"]
      self.stepTE = lkl["stepTE"]
      self.probTE = jnp.reshape(jnp.array(lkl["probTE"],dtype=jnp64),(self.nell,self.nstepsTE))
      self.coeffTE = jnp.asarray(natural_cubic_coeffs(nm.asarray(self.probTE)),dtype=jnp64)

  def _spline_loglike(self,x,coeff,nsteps):
    # x: (nell,) float grid coordinate D_ell/step. Index selection is discrete
    # (no gradient needed there); the cubic in the local float coordinate t
    # carries d/dCl and d2/dCl2. Out-of-range x is clamped to the edge interval
    # (and t to [0,1]), giving the edge-knot value with zero gradient in the
    # tail. This is an intentional, well-defined clamp — NOT parity with the old
    # jnp.take, which returned NaN for over-range indices and wrapped negatives.
    i = jnp.clip(jnp.astype(jnp.floor(x),jnp.int32),0,nsteps-2)
    t = jnp.clip(x-i,0.,1.)
    c = coeff[jnp.arange(self.nell),i]          # (nell, 4)
    logP = c[:,0] + t*(c[:,1] + t*(c[:,2] + t*c[:,3]))
    return jnp.sum(logP)

  def __call__(self,cls,nuisance_dict,chi2=False):
    cls = self._calib(cls,nuisance_dict)
    res = 0
    if self.has_cl[1]:
      x = cls[1,self.lmin:]*self.llp1/self.stepEE
      res += self._spline_loglike(x,self.coeffEE,self.nstepsEE)
    if self.has_cl[2]:
      x = cls[2,self.lmin:]*self.llp1/self.stepBB
      res += self._spline_loglike(x,self.coeffBB,self.nstepsBB)
    if self.has_cl[3]:
      x = cls[3,self.lmin:]*self.llp1/self.stepTE
      res += self._spline_loglike(x,self.coeffTE,self.nstepsTE)
    return res
