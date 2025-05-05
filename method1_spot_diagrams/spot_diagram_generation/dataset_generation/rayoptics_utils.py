
import rayoptics.optical.model_constants as mc
import rayoptics.elem.elements
from rayoptics.elem.surface import DecenterData
from rayoptics.raytr.opticalspec import FieldSpec
import numpy as np
from typing import List
import typing
from numpy.linalg import norm
from scipy.optimize import newton, fsolve
from dataclasses import dataclass
import dataset_generation.rayoptics_mine as rm
import dataset_generation.system_representation as sr # FIXME CIRCULAR

"""
Convention: functions with "ↆ" change some of their arguments


transformations:
each interface has a "decenter" that has one of these "types"
    - 'decenter': pos and orientation applied prior to surface
    - 'reverse': pos and orientation applied, as inverses, following surface in reverse
    - 'dec and return': pos and orientation applied prior to surface and then returned to initial frame by applying inverse
    - 'bend':  used for fold mirrors, orientation applied before and after surface


"""

#region Dealing with aspheric types

def surface_type(ifc):
    return ifc.profile.__class__.__name__ 

def surface_types(opm):
    return set([surface_type(ifc) for ifc in opm['seq_model'].ifcs])


#endregion

#region Dealing with materials
def is_air(medium):
    return medium.__class__.__name__ == "Air"

def get_n_v(medium, wl_nm):
    return medium.rindex(wl_nm), getattr(medium, "v", 0.0)

#endregion

#region Functions for spot diagrams

def treat_nones(grids: np.ndarray) -> np.ndarray:
    """
    as of rayoptics 0.85 with numpy > 1.21 there is a BUG (in rayoptics)

    grids as returned by seq_model.trace_grid could be  a list of ndarrays of dim. {N} of dtype=object (!) that can be of type
    None or ndarrays themselves of dimension {2}
    This function transforms this to a numpy array {N, 2} that has NaNs in the rows that are None in the original array 
    
    by changing the image_filter for spot diagrams to return array(nan,nan) instead
    we work around this bug so this function was simplified
    
    TODO - we can simplify further and remove the function (just concatenate already made ndarrays)
    
    """    
    l = list()
    for g in grids:
        new_arr = g
        l.append(new_arr)
    return np.array(l)



def spot_model(opt_model, num_rays, fov_idx, center):
    """
    get spot diagram for object for one fov
    returns list of spot diagrams, one for each wavelength that is defined for the model
    """
    seq_model = opt_model.seq_model
    osp = opt_model.optical_spec

    def spot(p, wi, ray_pkg, fld, wvl, foc):
        if ray_pkg is not None:
            image_pt = fld.ref_sphere[0]
            ray = ray_pkg[mc.ray] # ray_pkg
            dist = foc / ray[-1][mc.d][2]
            defocused_pt = ray[-1][mc.p] + dist*ray[-1][mc.d]
            if center == "ray":
                t_abr = defocused_pt - image_pt
            elif center == "zero":
                t_abr = defocused_pt
            else:
                raise ValueError()
            return np.array([t_abr[0], t_abr[1]])
        else:
            return np.full([2], np.nan) # BUG in rayoptics: new versions of numpy do not accept the "array of nones" that was returned here

    grids, rc  = seq_model.trace_grid(spot, fov_idx, num_rays=num_rays, form='list', append_if_none=True)
    grids = treat_nones(grids)
    return grids


#spot_model = spot_model_mine



def spot_masked(opt_model, num_rays, fov_idx, mask_width, center):
    """
    spot_model sends a square grid of rays and many do not pass the lens 
    this function ignores all rays outside of a circle inscribed in the square is masked so that all the rays outside of
    """
    sp = spot_model(opt_model, num_rays, fov_idx, center)
    X, Y = np.mgrid[0:num_rays, 0:num_rays]
    X, Y = X.flatten(), Y.flatten()
    criterion = lambda x_, y_: (x_ - (num_rays-1)/2)**2 + (y_ - (num_rays-1)/2)**2 <= (num_rays/2 - mask_width)**2
    mask = criterion(X,Y)
    masked_sp = sp[:, mask, :]
    return X[mask], Y[mask], masked_sp


#endregion

#region Modifying and examining scructures

def setup_opm_wlↆ(opm, wl_nm):
    # caution: changes opm
    osp = opm['optical_spec']
    osp['wvls'].set_from_list([[wl_nm,1]])
    osp['wvls'].reference_wvl = 0
    opm.update_model()

def setup_opm_fovsↆ(opm, fovs, conjugate="angle"):
    # caution: changes opm
    # DOUBT maybe needs to check type of fov (finite conjugates?)
    osp = opm['optical_spec']
    osp.field_of_view = FieldSpec(osp, key=("object", conjugate), flds=fovs, value=max(fovs))
    opm.update_model()

def setup_opm_middle_element_traslationsↆ(opm, lens_traslations):
    """
    lens_traslations[0] -- first air gap that is not the conjugate distance
    lens_traslations should be {len(air gaps) - 2} (no conjugate distance, no distance to screen) 
    but any higher number of inputs is accepted too (and the last ones are ignored)
    """
    # caution: changes opm
    sm = opm.seq_model
    N = len(lens_traslations)
    gaps = air_gaps(opm)
    assert N >= len(gaps) - 2, "Length unmatch"
    for i, j in enumerate(range(1, len(gaps)-1)):
        sm.gaps[gaps[j]].thi += lens_traslations[i]
    #osp.field_of_view.set_from_list(fovs)
    opm.update_model()
    
def setup_last_spaceↆ(opm, space: float):
    sm = opm.seq_model
    sm.gaps[-1].thi += space
    opm.update_model()

def setup_opm_tiltsↆ(opm, tilts, dec_type="decenter"):
    """
    tilts: {elements, 3}: Euler angles of lens tilts dec and return
    """
    # caution: changes opm
    lenses = elements(opm)
    assert tilts.shape[0] == len(lenses), "Length unmatch"
    sm = opm.seq_model
    for i in range(len(lenses)):
        for idx in lenses[i]:
            if sm.ifcs[idx].decenter is None:
                sm.ifcs[idx].decenter = DecenterData(dec_type)
            elif sm.ifcs[idx].decenter._dtype != dec_type:
                raise ValueError("decentering on a differently decentered object")
            sm.ifcs[idx].decenter.euler[0] = tilts[i,0]
            sm.ifcs[idx].decenter.euler[1] = tilts[i,1]
            sm.ifcs[idx].decenter.euler[2] = tilts[i,2]
    opm.update_model()


def setup_opm_middle_element_dxdyↆ(opm, dxdy, dec_type="decenter"):
    """
    tilts: {elements, 2}: displacements in x and y of lenses
    """
    # caution: changes opm
    lenses = elements(opm)
    assert dxdy.shape[0] == len(lenses), "Length unmatch"
    sm = opm.seq_model
    for i in range(len(lenses)):
        for idx in lenses[i]:
            if sm.ifcs[idx].decenter is None:
                sm.ifcs[idx].decenter = DecenterData(dec_type)
            elif sm.ifcs[idx].decenter._dtype != dec_type:
                raise ValueError("decentering on a differently decentered object")
            sm.ifcs[idx].decenter.dec[0] = dxdy[i,0]
            sm.ifcs[idx].decenter.dec[1] = dxdy[i,1]
    opm.update_model()

def setup_opm_middle_element_dzↆ(opm, dz):
    """
    tilts: {elements, 1}: displacements in z of lenses / should give equivalent results to displacements
    """
    # caution: changes opm
    lenses = elements(opm)
    assert dz.shape[0] == len(lenses), "Length unmatch"
    sm = opm.seq_model
    for i in range(len(lenses)):
        for idx in lenses[i]:
            if sm.ifcs[idx].decenter is None:
                sm.ifcs[idx].decenter = DecenterData('decenter')
            elif sm.ifcs[idx].decenter._dtype != "decenter":
                raise ValueError("decentering on a differently decentered object")
            sm.ifcs[idx].decenter = DecenterData('decenter')
            sm.ifcs[idx].decenter.dec[2] = dz[i,0]
    opm.update_model()

def setup_opm_sdsↆ(opm, sds):
    elements_lists = elements(opm)
    elements_objects_list = elements_objects(opm)
    sm = opm.seq_model
    for i in range(len(sds)):
        sm.ifcs[i+1].max_aperture = sds[i]
    for i, (e_list, e) in enumerate(zip(elements_lists, elements_objects_list)):
        sds_el = [sds[j-1] for j in e_list]
        if len(set(sds_el)) != 1: # if not all semidiameters in the element are equal
            print("WARNING: element with different sds, taking max")
        el_sd = max(sds_el)
        e.sd = el_sd
        e._sd = el_sd
        e.edge_extent = (-el_sd, el_sd)
        
    
    
def elements(opm):
    """ for each element or cemented element gives the indices of its surfaces (0 is first surface of opm system, 
     a dummy element that represents the conjugate, 1 is the first physical interface )
     they represent elements in lenses that cannot be considered separately 
     
     interfaces with these indices are part of cemented systems
     gaps with these indices are part of a cemented system, apart from the last one for every system
    """
     
    em = opm.ele_model
    
    return [x.idx_list() for x in em.elements if isinstance(x, rayoptics.elem.elements.Element) or 
                                                 isinstance(x, rayoptics.elem.elements.CementedElement)]
    # check .idx_list for list of surfaces

def elements_objects(opm):
    """ for each element or cemented element gives the indices of its surfaces (0 is first surface of opm system, 
     a dummy element that represents the conjugate, 1 is the first physical interface )
     they represent elements in lenses that cannot be considered separately 
     
     interfaces with these indices are part of cemented systems
     gaps with these indices are part of a cemented system, apart from the last one for every system
    """
     
    em = opm.ele_model
    
    return [x for x in em.elements if isinstance(x, rayoptics.elem.elements.Element) or 
                                                 isinstance(x, rayoptics.elem.elements.CementedElement)]
    # check .idx_list for list of surfaces

def air_gaps(opm):
    """
    given an opm it gives the indices of the air gaps
    gaps with these indices represent air
    interfaces with these indices represent interfaces immediatelt before air (and are the last of a cemented element)
    
    beware: air gap [0] is the conjugate distance, air gap [-1] is usually the distance before the screen
    """
    # for each element or cemented element gives the indices of its surfaces
    # they represent elements in lenses that cannot be considered separately
    em = opm.ele_model
    
    return [x.idx for x in em.elements if isinstance(x, rayoptics.elem.elements.AirGap)]
    # check .idx_list for list of surfaces

#endregion
