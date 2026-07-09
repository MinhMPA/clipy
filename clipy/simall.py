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

  def __call__(self,cls,nuisance_dict,chi2=False):
    cls = self._calib(cls,nuisance_dict)
    res = 0
    if self.has_cl[1]:
      dl = jnp.astype(jnp.floor(cls[1,self.lmin:]*self.llp1/self.stepEE),jnp.int32)
      res += jnp.sum(jnp.take(self.probEE,dl,axis=1).diagonal())
    if self.has_cl[2]:
      dl = jnp.astype(jnp.floor(cls[2,self.lmin:]*self.llp1/self.stepBB),jnp.int32)
      res += jnp.sum(jnp.take(self.probBB,dl,axis=1).diagonal())
    if self.has_cl[3]:
      dl = jnp.astype(jnp.floor(cls[3,self.lmin:]*self.llp1/self.stepTE),jnp.int32)
      res += jnp.sum(jnp.take(self.probTE,dl,axis=1).diagonal())

    return res
