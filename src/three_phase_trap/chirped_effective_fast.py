"""Cached scalar evaluation of the same tested slow force; no mode removal."""
from __future__ import annotations
import numpy as np
from .chirped_effective import ChirpedAveragedModel


class CachedChirpedModel(ChirpedAveragedModel):
    def __post_init__(self):
        super().__post_init__()
        q=self.quadratures
        coefficients=[np.polynomial.polynomial.polyder(c,k)/q.reference_radius**k
                      for k in (1,2) for c in (q.cosine,q.sine)]
        size=max(map(len,coefficients))
        self.derivatives=np.stack([np.pad(c,(0,size-len(c))) for c in coefficients],axis=1)

    def fields(self,position):
        z=complex(*position)/self.quadratures.reference_radius
        dc,ds,hc,hs=np.polynomial.polynomial.polyval(z,self.derivatives)
        ec,es=np.array([-dc.real,dc.imag]),np.array([-ds.real,ds.imag])
        jc=np.array([[-hc.real,hc.imag],[hc.imag,hc.real]])
        js=np.array([[-hs.real,hs.imag],[hs.imag,hs.real]])
        return ec,es,jc,js

    def geometric_terms(self,position):
        ec,es,jc,js=self.fields(position)
        return jc@es-js@ec,jc@js-js@jc

    def acceleration(self,position,velocity,time):
        _,voltage,f=self.drive.sample(time)
        ec,es,jc,js=self.fields(position)
        omega=2*np.pi*f
        coupling=(self.charge*voltage/self.mass)**2
        acceleration=-coupling/(2*omega**2)*(jc@ec+js@es)
        if self.mode=="pseudo":
            return acceleration
        coefficient=coupling/omega**3
        acceleration-=coefficient*((jc@js-js@jc)@velocity)
        if self.mode=="inductive":
            previous,fdot=self.drive.frequency_hz,0.
            for start,duration,final in self.drive.legs:
                if start<time<start+duration:
                    s=(time-start)/duration
                    fdot+=(final-previous)*(6*s-6*s*s)/duration
                previous=final
            acceleration+=coefficient*.5*fdot/f*(jc@es-js@ec)
        return acceleration
