import typing
from dataclasses import dataclass
import numpy as np
from typing import List, Optional, Any
from numpy.linalg import norm
from scipy.optimize import newton, fsolve
import rayoptics.optical.model_constants as mc
import itertools
import enum
import re
import dataset_generation.rayoptics_utils as ryu
import dataset_generation.system_representation as sr
from dataset_generation.struct_data import RaySegMine, RayPkgMine, TransmissionType, GeometryType, Geom, LocalTransform, Interface, Gap_wv, FieldParams, Path, PathIterator, RefSphere, ChiefRayPkg, FieldComputed, Grid, TransformType, ElementStruct
"""
see
/home/tom/anaconda3/envs/py39/lib/python3.9/site-packages/rayoptics/

"""

# Fraunhofer spectral lines
WV_D_NM =  587.5618
WV_C_NM =  656.2725 
WV_F_NM =  486.1327

BUCHDAL_B = -0.064667
BUCHDAL_M = -1.604048

MAX_ASPH_COEFF = 20 # r^21


CORRESP_TTYPE = {"dummy": TransmissionType.DUMMY,
                 "transmit": TransmissionType.REFRACT,
                 "reflect": TransmissionType.REFLECT}
    
CORRESP_GTYPE = {"Spherical": GeometryType.SPHERICAL, 
                 "Conic": GeometryType.CONIC,
                 "EvenPolynomial": GeometryType.EVEN_POLY,
                 "RadianPolynomial": GeometryType.GENERAL_POLY}

CORRESP_TRANSF_TYPE = {"decenter": TransformType.ENTRANCE,
                       "dec and return": TransformType.ENTRANCE_EXIT_REV}

def profile2geometry(profile):
    gtype = CORRESP_GTYPE[profile.__class__.__name__]
    radius_of_curvature = profile.r
    c = 1/radius_of_curvature if radius_of_curvature != 0.0 else 0.0
    ec = 1.0
    al = np.zeros(MAX_ASPH_COEFF)
    if gtype in (GeometryType.CONIC, GeometryType.EVEN_POLY, GeometryType.GENERAL_POLY):
        ec = profile.ec
        # length limit if sm.ifcs[i].profile.coefs is longer than 20 (radial) or 10 (even)
        if gtype == GeometryType.GENERAL_POLY:
            al[:len(profile.coefs)] = np.array(profile.coefs)[:MAX_ASPH_COEFF]
        elif gtype == GeometryType.EVEN_POLY:
            al[1::2][:len(profile.coefs)] = np.array(profile.coefs)[:MAX_ASPH_COEFF//2]
    return Geom(gtype, cv=c, ec=ec, a=al)




class TraceError(Exception):
    """ Exception raised when ray tracing a model """
    surf: typing.Optional[typing.Any]
    ray_pkg: typing.Optional[typing.Any]
    ifc: typing.Optional[typing.Any]
    prev_tfrm: typing.Optional[typing.Any]


class TraceMissedSurfaceError(TraceError):
    """ Exception raised when ray misses an interface
    first raised with no content, then filled by trace_raw """
    def __init__(self, ifc=None, prev_seg=None):
        self.ifc = ifc
        self.prev_seg = prev_seg


class TraceTIRError(TraceError):
    """ Exception raised when ray TIRs (total internal reflection) at an interface,
    first raised with no content, then filled by trace_raw """
    def __init__(self, inc_dir, normal, prev_indx, follow_indx):
        self.ifc = None
        self.int_pt = None
        self.inc_dir = inc_dir
        self.normal = normal
        self.prev_indx = prev_indx
        self.follow_indx = follow_indx


class TraceEvanescentRayError(TraceError):
    """ Exception raised when ray diffracts evanescently at an interface,
    first raised with no content, then filled by trace_raw """
    def __init__(self, ifc, int_pt, inc_dir, normal, prev_indx, follow_indx):
        self.ifc = ifc
        self.int_pt = int_pt
        self.inc_dir = inc_dir
        self.normal = normal
        self.prev_indx = prev_indx
        self.follow_indx = follow_indx


class TraceRayBlockedError(TraceError):
    """ Exception raised when ray is blocked by an aperture on an interface """
    def __init__(self, ifc, int_pt):
        self.ifc = ifc
        self.int_pt = int_pt
    
    
    
# axis sequences for Euler angles
_NEXT_AXIS = [1, 2, 0, 1]

# map axes strings to/from tuples of inner axis, parity, repetition, frame
_AXES2TUPLE = {
    'sxyz': (0, 0, 0, 0), 'sxyx': (0, 0, 1, 0), 'sxzy': (0, 1, 0, 0),
    'sxzx': (0, 1, 1, 0), 'syzx': (1, 0, 0, 0), 'syzy': (1, 0, 1, 0),
    'syxz': (1, 1, 0, 0), 'syxy': (1, 1, 1, 0), 'szxy': (2, 0, 0, 0),
    'szxz': (2, 0, 1, 0), 'szyx': (2, 1, 0, 0), 'szyz': (2, 1, 1, 0),
    'rzyx': (0, 0, 0, 1), 'rxyx': (0, 0, 1, 1), 'ryzx': (0, 1, 0, 1),
    'rxzx': (0, 1, 1, 1), 'rxzy': (1, 0, 0, 1), 'ryzy': (1, 0, 1, 1),
    'rzxy': (1, 1, 0, 1), 'ryxy': (1, 1, 1, 1), 'ryxz': (2, 0, 0, 1),
    'rzxz': (2, 0, 1, 1), 'rxyz': (2, 1, 0, 1), 'rzyz': (2, 1, 1, 1)}

_TUPLE2AXES = dict((v, k) for k, v in _AXES2TUPLE.items())

# For testing whether a number is close to zero
_EPS4 = np.finfo(float).eps * 4.0


def euler2mat(ai, aj, ak, axes='sxyz'):
    """Return rotation matrix from Euler angles and axis sequence.

    Parameters
    ----------
    ai : float
        First rotation angle (according to `axes`).
    aj : float
        Second rotation angle (according to `axes`).
    ak : float
        Third rotation angle (according to `axes`).
    axes : str, optional
        Axis specification; one of 24 axis sequences as string or encoded
        tuple - e.g. ``sxyz`` (the default).

    Returns
    -------
    mat : array (3, 3)
        Rotation matrix or affine.

    Examples
    --------
    >>> R = euler2mat(1, 2, 3, 'syxz')
    >>> np.allclose(np.sum(R[0]), -1.34786452)
    True
    >>> R = euler2mat(1, 2, 3, (0, 1, 0, 1))
    >>> np.allclose(np.sum(R[0]), -0.383436184)
    True
    """
    firstaxis, parity, repetition, frame = _AXES2TUPLE[axes]

    i = firstaxis
    j = _NEXT_AXIS[i+parity]
    k = _NEXT_AXIS[i-parity+1]

    if frame:
        ai, ak = ak, ai
    if parity:
        ai, aj, ak = -ai, -aj, -ak

    si, sj, sk = np.sin(ai), np.sin(aj), np.sin(ak)
    ci, cj, ck = np.cos(ai), np.cos(aj), np.cos(ak)
    cc, cs = ci*ck, ci*sk
    sc, ss = si*ck, si*sk

    M = np.eye(3)
    if repetition:
        M[i, i] = cj
        M[i, j] = sj*si
        M[i, k] = sj*ci
        M[j, i] = sj*sk
        M[j, j] = -cj*ss+cc
        M[j, k] = -cj*cs-sc
        M[k, i] = -sj*ck
        M[k, j] = cj*sc+cs
        M[k, k] = cj*cc-ss
    else:
        M[i, i] = cj*ck
        M[i, j] = sj*sc-cs
        M[i, k] = sj*cc+ss
        M[j, i] = cj*sk
        M[j, j] = sj*ss+cc
        M[j, k] = sj*cs-sc
        M[k, i] = -sj
        M[k, j] = cj*si
        M[k, k] = cj*ci
    return M


def apply_vignetting(fld, pupil):
    vig_pupil = pupil[:]
    if pupil[0] < 0.0:
        if fld.vlx != 0.0:
            vig_pupil[0] *= (1.0 - fld.vlx)
    else:
        if fld.vux != 0.0:
            vig_pupil[0] *= (1.0 - fld.vux)
    if pupil[1] < 0.0:
        if fld.vly != 0.0:
            vig_pupil[1] *= (1.0 - fld.vly)
    else:
        if fld.vuy != 0.0:
            vig_pupil[1] *= (1.0 - fld.vuy)
    return vig_pupil

def obj_coords(fld: FieldParams, obj_dist, enp_dist, red, fld_is_relative, relative_value, object_image, height_angle):
    """
    fld contains fld.x, fld.y
    """
    fld_coord = np.array([fld.field_x, fld.field_y, 0.0])
    if fld_is_relative:
        fld_coord *= relative_value

    #fod = self.optical_spec.opt_model['ar']['parax_data'].fod
    if object_image == 'object' and height_angle == 'angle':
        dir_tan = np.tan(np.deg2rad(fld_coord))
        obj_pt = -dir_tan*(obj_dist+enp_dist)
    elif object_image == 'object' and height_angle == 'height':
        obj_pt = fld_coord
    elif object_image == 'image' and height_angle == 'height':
        img_pt = fld_coord
        obj_pt = red*img_pt
    else:
        raise ValueError()
    return obj_pt

def point_inside_surface(max_aperture, x: float, y: float, fuzz: float = 1e-5) -> bool:
    """ Returns True if the point (x, y) is inside the clear aperture. 
    
    Args:
        x: x coodinate of the test point
        y: y coodinate of the test point
        fuzz: tolerance on test pt/aperture comparison, 
                i.e. pt fuzzy <= surface_od
    """
    return np.sqrt(x*x + y*y) <= max_aperture + fuzz

def point_inside(max_aperture, x, y, clear_apertures):
    is_inside = True
    if len(clear_apertures) > 0:
        for ca in clear_apertures:
            is_inside = is_inside and ca.point_inside(x, y)
            if not is_inside:
                return is_inside
    else:
        return point_inside_surface(max_aperture, x, y)

    
def phase(ifc, inc_pt, d_in, normal, z_dir, wvl, n_in, n_out):
    """ apply phase shift to incoming direction, d_in, about normal """
    try:
        d_out, dW = ifc.phase(inc_pt, d_in, normal, z_dir, wvl, n_in, n_out)
        return d_out, dW
    except ValueError:
        raise TraceEvanescentRayError(ifc, inc_pt, d_in, normal, n_in, n_out)

def bend(d_in, normal, n_in, n_out):
    """ refract incoming direction, d_in, about normal """
    normal_len = norm(normal)
    cosI = np.dot(d_in, normal)/normal_len
    sinI_sqr = 1.0 - cosI*cosI
    inside_sqrt = n_out*n_out - n_in*n_in*sinI_sqr
    if inside_sqrt < 0.0:
        raise TraceTIRError(d_in, normal, n_in, n_out)
    n_cosIp = np.copysign(np.sqrt(inside_sqrt), cosI)
    alpha = n_cosIp - n_in*cosI
    d_out = (n_in*d_in + alpha*normal)/n_out
    return d_out



def reflect(d_in, normal):
    """ reflect incoming direction, d_in, about normal """
    normal_len = norm(normal)
    cosI = np.dot(d_in, normal)/normal_len
    d_out = d_in - 2.0*cosI*normal
    return d_out

def normalize(v):
    """ return normalized version of input vector v """
    length = norm(v)
    if length == 0.0:
        return v
    else:
        return v/length

def sphere_normal(cv, point):
    return normalize(sphere_df(cv,point))

def sphere_intersect(cv, p, d, z_dir):
    ''' Intersection with a sphere, starting from an arbitrary point. '''

#        return super().intersect(p, d, eps, z_dir)
    # Substitute expressions equivalent to Welford's 4.8 and 4.9
    # For quadratic equation ax**2 + bx + c = 0:
    #  ax2 = 2a
    #  cx2 = 2c
    ax2 = cv
    cx2 = cv * p.dot(p) - 2*p[2]
    b = cv * d.dot(p) - d[2]
    try:
        # Use z_dir to pick correct root
        s = cx2/(z_dir*np.sqrt(b*b - ax2*cx2) - b)
    except ValueError:
        raise TraceMissedSurfaceError

    p1 = p + s*d
    return s, p1

def conic_intersect(cv, ec, p, d, eps, z_dir):
    ''' Intersection with a conic, starting from an arbitrary point.'''

    # For quadratic equation ax**2 + bx + c = 0:
    #  ax2 = 2a
    #  cx2 = 2c
    cc = ec - 1.0
    ax2 = cv*(1. + cc*d[2]*d[2])
    cx2 = cv*(p[0]*p[0] + p[1]*p[1] + ec*p[2]*p[2]) - 2.0*p[2]
    b = cv*(d[0]*p[0] + d[1]*p[1] + ec*d[2]*p[2]) - d[2]
    try:
        # Use z_dir to pick correct root
        s = cx2/(z_dir*np.sqrt(b*b - ax2*cx2) - b)
    except ValueError:
        raise TraceMissedSurfaceError

    p1 = p + s*d
    return s, p1


def conic_df(cv, ec, p):
    cc = ec - 1.0
    return np.array(
                [-cv*p[0],
                 -cv*p[1],
                 1.0-(cc+1.0)*cv*p[2]])

def conic_sag(cv, ec, x, y):
    r2 = x*x + y*y
    cc = ec - 1.0
    try:
        z = cv*r2/(1. + np.sqrt(1. - (cc+1.0)*cv*cv*r2))
    except ValueError:
        return float("nan")
    return z

def intersect_spencer(f, df, p0, d, eps, z_dir):
    ''' Intersect a profile, starting from an arbitrary point.

    From Spencer and Murty, `General Ray-Tracing Procedure
    <https://doi.org/10.1364/JOSA.52.000672>`_

    Args:
        p0:  start point of the ray in the profile's coordinate system
        d:  direction cosine of the ray in the profile's coordinate system
        z_dir: +1 if propagation positive direction, -1 if otherwise
        eps: numeric tolerance for convergence of any iterative procedure

    Returns:
        tuple: distance to intersection point *s1*, intersection point *p*

    Raises:
        :exc:`~rayoptics.raytr.traceerror.TraceMissedSurfaceError`
    '''
    p = p0
    s1 = -f(p)/np.dot(d, df(p))
    delta = abs(s1)
    # print("intersect", s1)
    iter = 0
    while delta > eps and iter < 1000:
        p = p0 + s1*d
        s2 = s1 - f(p)/np.dot(d, df(p))
        delta = abs(s2 - s1)
        # print("intersect", s1, s2, delta)
        s1 = s2
        iter += 1
    # print('intersect iter =', iter)
    return s1, p

def genpoly_sag(cv, ec, coefs, max_nonzero_coef, x, y):
    r2 = x*x + y*y
    r = np.sqrt(r2)
    try:
        # sphere + conic contribution
        z = cv*r2/(1. + np.sqrt(1. - ec*cv*cv*r2))
    except ValueError:
        raise TraceMissedSurfaceError

    # polynomial asphere contribution
    z_asp = 0.0
    r_pow = r
    for coef in coefs[:max_nonzero_coef]:
        z_asp += coef*r_pow
        r_pow *= r

    z_tot = z + z_asp
    return z_tot
    
def genpoly_f(cv, ec, coefs, max_nonzero_coef, p):
    return p[2] - genpoly_sag(cv, ec, coefs, max_nonzero_coef, p[0], p[1])

def genpoly_df(cv, ec, coefs, max_nonzero_coef, p):
    # sphere + conic contribution
    r2 = p[0]*p[0] + p[1]*p[1]
    r = np.sqrt(r2)
    e = cv/np.sqrt(1. - ec*cv*cv*r2)

    # polynomial asphere contribution - compute using Horner's Rule
    e_asp = 0.0
    if r == 0.0:
        r_pow = 1.0
    else:
        # Initialize to 1/r because we multiply by r's components p[0] and
        # p[1] at the final normalization step.
        r_pow = 1/r
    c_coef = 1.0
    for coef in coefs[:max_nonzero_coef]:
        e_asp += c_coef*coef*r_pow
        c_coef += 1.0
        r_pow *= r

    e_tot = e + e_asp
    return np.array([-e_tot*p[0], -e_tot*p[1], 1.0])

def genpoly_intersect(cv, ec, coefs, p0, d, eps, z_dir):
    max_nonzero_coef = len(coefs) if coefs[-1] != 0 else  np.max(np.nonzero(coefs))
    f = lambda p: genpoly_f(cv, ec, coefs, max_nonzero_coef, p)
    df = lambda p: genpoly_df(cv, ec, coefs, max_nonzero_coef, p)
    return intersect_spencer(f, df, p0, d, eps, z_dir)

"""
sphere: spherical surface tangent to z=0,x=0,y=0, with the center towards the z>0 direction
"""

def sphere_df(cv, p):
    return np.array(
            [-cv*p[0], -cv*p[1], 1.0-cv*p[2]])

def sphere_sag(cv, x, y):
    if cv != 0.0:
        r = 1/cv
        try:
            adj = np.sqrt(r*r - x*x - y*y)
        except ValueError:
            raise TraceMissedSurfaceError(None, (x, y))
        else:
            return r*(1 - abs(adj/r))
    else:
        return 0
        

def intersect(profile_type, cv, ec, a, p, d, z_dir, eps):
    if profile_type == GeometryType.SPHERICAL:
        return sphere_intersect(cv, p, d, z_dir)
    elif profile_type == GeometryType.CONIC:
        return conic_intersect(cv, ec, p, d, eps,  z_dir)
    elif profile_type == GeometryType.EVEN_POLY or profile_type == GeometryType.GENERAL_POLY:
        return genpoly_intersect(cv, ec, a, p, d, eps, z_dir)
    else:
        raise ValueError()

def normal(profile_type, cv, ec, a, p):
    if profile_type == GeometryType.SPHERICAL:
        return sphere_normal(cv, p)
    elif profile_type == GeometryType.CONIC:
        return normalize(conic_df(cv, ec, p))
    elif profile_type == GeometryType.EVEN_POLY or profile_type == GeometryType.GENERAL_POLY:
        max_nonzero_coef = len(a) if a[-1] != 0 else  np.max(np.nonzero(a))
        return normalize(genpoly_df(cv, ec, a, max_nonzero_coef, p))
    else:
        raise ValueError()

def sag(profile_type, cv, ec, a, x, y):
    if profile_type == GeometryType.SPHERICAL:
        return sphere_sag(cv, x, y)
    elif profile_type == GeometryType.CONIC:
        return conic_sag(cv, ec, x, y)
    elif profile_type == GeometryType.EVEN_POLY or profile_type == GeometryType.GENERAL_POLY:
        max_nonzero_coef = len(a) if a[-1] != 0 else  np.max(np.nonzero(a))
        return genpoly_sag(cv, ec, a, max_nonzero_coef, x, y)
    else:
        raise ValueError()

def get_wv(wavelength):
    """Return the wavelength in micrometers."""
    return wavelength*1e-3


def omega(delta_lambda):
    """Calculate the Buchdahl chromatic coordinate."""
    return delta_lambda/(1 + 2.5*delta_lambda)


def buchdal_2_n(nd, vd, wv_nm):
    if vd==0.0:
        return nd
    wv_d_um = 1e-3 * WV_D_NM
    wv_F_um = 1e-3 * WV_F_NM
    wv_C_um = 1e-3 * WV_C_NM
    wv_um = 1e-3 * wv_nm
    
    omF = omega(wv_F_um - wv_d_um)
    omC = omega(wv_C_um - wv_d_um)
    delta_om = omF - omC
    delta_om2 = omF**2 - omC**2
    
    dFC = (nd - 1.0)/vd
    v2 = (dFC - BUCHDAL_B*delta_om)/(BUCHDAL_M*delta_om - delta_om2)
    v1 = BUCHDAL_B + BUCHDAL_M*v2
    rind0 = nd
    coefs = np.array([v1, v2])
    om = omega(wv_um - wv_d_um)
    return rind0 + coefs[0]*om + coefs[1]*om**2

def paraxial_trace(path, start, start_yu, start_yu_bar):
    """ perform a paraxial raytrace of 2 linearly independent rays """
    ht, slp, aoi = range(3)
    p_ray = []
    p_ray_bar = []

    b4_ifc, b4_gap, _, b4_rndx, z_dir_before = next(path)
    n_before = b4_rndx if z_dir_before > 0 else -b4_rndx

    b4_yui = start_yu
    b4_yui_bar = start_yu_bar
    if start == 1:
        # compute object coords from 1st surface data
        t0 = b4_gap.thi
        obj_ht = start_yu[ht] - t0*start_yu[slp]
        obj_htb = start_yu_bar[ht] - t0*start_yu_bar[slp]
        b4_yui = [obj_ht, start_yu[slp]]
        b4_yui_bar = [obj_htb, start_yu_bar[slp]]

    cv = b4_ifc.profile_cv
    # calculate angle of incidence (aoi)
    aoi = b4_yui[slp] + b4_yui[ht] * cv
    aoi_bar = b4_yui_bar[slp] + b4_yui_bar[ht] * cv
    b4_yui.append(aoi)
    b4_yui_bar.append(aoi_bar)

    p_ray.append(b4_yui)
    p_ray_bar.append(b4_yui_bar)

    # loop over remaining surfaces in path
    while True:
        try:
            ifc, gap, _, rndx, z_dir_after = next(path)

            # Transfer
            t = b4_gap.thi
            cur_ht = b4_yui[ht] + t * b4_yui[slp]
            cur_htb = b4_yui_bar[ht] + t * b4_yui_bar[slp]

            # Refraction/Reflection
            if ifc.interact_mode == 'dummy':
                cur_slp = b4_yui[slp]
                cur_slpb = b4_yui_bar[slp]
            else:
                n_after = rndx if z_dir_after > 0 else -rndx

                k = n_before/n_after
    
                # calculate slope after refraction/reflection
                pwr = ifc.optical_power
                cur_slp = k * b4_yui[slp] - cur_ht * pwr/n_after
                cur_slpb = k * b4_yui_bar[slp] - cur_htb * pwr/n_after

                n_before = n_after
                z_dir_before = z_dir_after
    
            # calculate angle of incidence (aoi)
            cv = ifc.profile_cv
            aoi = cur_slp + cur_ht * cv
            aoi_bar = cur_slpb + cur_htb * cv

            yu = [cur_ht, cur_slp, aoi]
            yu_bar = [cur_htb, cur_slpb, aoi_bar]

            p_ray.append(yu)
            p_ray_bar.append(yu_bar)

            b4_yui = yu
            b4_yui_bar = yu_bar

            b4_gap = gap

        except StopIteration:
            break

    return p_ray, p_ray_bar


def compute_first_order(opt_model, stop, wvl):
    """ Returns paraxial axial and chief rays, plus first order data. """
    # paraxial ray data at an interface: height, n*slope, n*angle of incidence
    ht, slp, aoi = range(3)
    
    seq_model = opt_model.seq_model
    start = 1
    n_0 = seq_model.z_dir[start-1]*seq_model.central_rndx(start-1)
    uq0 = 1/n_0
    p_ray, q_ray = paraxial_trace(seq_model.path(wl=wvl), start,
                                  [1., 0.], [0., uq0])

    n_k = seq_model.z_dir[-1]*seq_model.central_rndx(-1)
    img = -2 if seq_model.get_num_surfaces() > 2 else -1
    ak1 = p_ray[img][ht]
    bk1 = q_ray[img][ht]
    ck1 = n_k*p_ray[img][slp]
    dk1 = n_k*q_ray[img][slp]

    # print(p_ray[-2][ht], q_ray[-2][ht], n_k*p_ray[-2][slp], n_k*q_ray[-2][slp])
    # print(ak1, bk1, ck1, dk1)

    # The code below computes the object yu and yu_bar values
    orig_stop = stop
    if stop is None:
        if opt_model.parax_model.ax:
            # floating stop surface - use parax_model for starting data
            ax = opt_model.parax_model.ax
            pr = opt_model.parax_model.pr
            yu = [0., ax[0][slp]/n_0]
            yu_bar = [pr[0][ht], pr[0][slp]/n_0]
        else:
            # temporarily set stop to surface 1
            stop = 1

    if stop is not None:
        n_s = seq_model.z_dir[stop]*seq_model.central_rndx(stop)
        as1 = p_ray[stop][ht]
        bs1 = q_ray[stop][ht]
        cs1 = n_s*p_ray[stop][slp]
        ds1 = n_s*q_ray[stop][slp]

        # find entrance pupil location w.r.t. first surface
        ybar1 = -bs1
        ubar1 = as1
        n_0 = seq_model.gaps[0].medium.rindex(wvl)
        enp_dist = -ybar1/(n_0*ubar1)

        thi0 = seq_model.gaps[0].thi

        # calculate reduction ratio for given object distance
        red = dk1 + thi0*ck1
        obj2enp_dist = thi0 + enp_dist

        yu = [0., 1.]
        pupil = opt_model.optical_spec.pupil
        aperture, obj_img_key, value_key = pupil.key
        if obj_img_key == 'object':
            if value_key == 'pupil':
                slp0 = 0.5*pupil.value/obj2enp_dist
            elif value_key == 'f/#':
                slp0 = -1./(2.0*pupil.value)
            elif value_key == 'NA':
                slp0 = n_0*np.tan(np.arcsin(pupil.value/n_0))
            else:
                raise ValueError()
        elif obj_img_key == 'image':
            if value_key == 'f/#':
                slpk = -1./(2.0*pupil.value)
                slp0 = slpk/red
            elif value_key == 'NA':
                slpk = n_k*np.tan(np.arcsin(pupil.value/n_k))
                slp0 = slpk/red
            else:
                raise ValueError()
        else:
            raise ValueError()
        yu = [0., slp0]

        yu_bar = [1., 0.]
        fov = opt_model.optical_spec.field_of_view
        field, obj_img_key, value_key = fov.key
        max_fld, fn = fov.max_field()
        if max_fld == 0.0:
            max_fld = 1.0
        if obj_img_key == 'object':
            if value_key == 'angle':
                ang = np.radians(max_fld)
                slpbar0 = np.tan(ang)
                ybar0 = -slpbar0*obj2enp_dist
            elif value_key == 'height':
                ybar0 = -max_fld
                slpbar0 = -ybar0/obj2enp_dist
            else:
                raise ValueError()
        elif obj_img_key == 'image':
            if value_key == 'height':
                ybar0 = red*max_fld
                slpbar0 = -ybar0/obj2enp_dist
            else:
                raise ValueError()
        else:
            raise ValueError()
        yu_bar = [ybar0, slpbar0]

    stop = orig_stop

    # We have the starting coordinates, now trace the rays
    ax_ray, pr_ray = paraxial_trace(seq_model.path(wl=wvl), 0, yu, yu_bar) # type: ignore

    # Calculate the optical invariant
    n_0 = seq_model.central_rndx(0)
    opt_inv = n_0*(ax_ray[1][ht]*pr_ray[0][slp] - pr_ray[1][ht]*ax_ray[0][slp])

    # Fill in the contents of the FirstOrderData struct
    class FirstOrderData(object):
        opt_inv : typing.Any
        obj_dist : typing.Any
        img_dist : typing.Any
        power : typing.Any
        efl : typing.Any
        pp1 : typing.Any
        ppk : typing.Any
        ffl : typing.Any
        bfl : typing.Any
        fno : typing.Any
        m : typing.Any
        red : typing.Any
        n_obj : typing.Any
        n_img : typing.Any
        img_ht : typing.Any
        obj_ang : typing.Any
        enp_dist : float
        exp_dist : typing.Any
        enp_radius : float
        exp_radius : typing.Any
        obj_na : typing.Any
        img_na : typing.Any

    fod = FirstOrderData()
    fod.opt_inv = opt_inv
    fod.obj_dist = obj_dist = seq_model.gaps[0].thi
    if ck1 == 0.0:
        fod.img_dist = img_dist = 1e10
        fod.power = 0.0
        fod.efl = 0.0
        fod.pp1 = 0.0
        fod.ppk = 0.0
    else:
        fod.img_dist = img_dist = -ax_ray[img][ht]/ax_ray[img][slp]
        fod.power = -ck1
        fod.efl = -1.0/ck1
        fod.pp1 = (dk1 - 1.0)*(n_0/ck1)
        fod.ppk = (p_ray[-2][ht] - 1.0)*(n_k/ck1)
    fod.ffl = fod.pp1 - fod.efl
    fod.bfl = fod.efl - fod.ppk
    fod.fno = -1.0/(2.0*n_k*ax_ray[-1][slp])

    fod.m = ak1 + ck1*img_dist/n_k
    fod.red = dk1 + ck1*obj_dist
    fod.n_obj = n_0
    fod.n_img = n_k
    fod.img_ht = -fod.opt_inv/(n_k*ax_ray[-1][slp])
    fod.obj_ang = np.degrees(np.arctan(pr_ray[0][slp]))
    if pr_ray[0][slp] != 0:
        nu_pr0 = n_0*pr_ray[0][slp]
        fod.enp_dist = -pr_ray[1][ht]/nu_pr0
        fod.enp_radius = abs(fod.opt_inv/nu_pr0)
    else:
        fod.enp_dist = -1e10
        fod.enp_radius = 1e10

    if pr_ray[-1][slp] != 0:
        fod.exp_dist = -(pr_ray[-1][ht]/pr_ray[-1][slp] - fod.img_dist)
        fod.exp_radius = abs(fod.opt_inv/(n_k*pr_ray[-1][slp]))
    else:
        fod.exp_dist = -1e10
        fod.exp_radius = 1e10

    # compute object and image space numerical apertures
    fod.obj_na = n_0*np.sin(np.arctan(seq_model.z_dir[0]*ax_ray[0][slp]))
    fod.img_na = n_k*np.sin(np.arctan(seq_model.z_dir[-1]*ax_ray[-1][slp]))

def get_ifc_additional_data(ifc, z_dir):
    """ just for compatibility, some functions we won't need for our code
    """
    out = dict()
    is_additional = False
    if len(ifc.clear_apertures) > 0:
        is_additional = True
    if hasattr(ifc, 'phase_element'):
        is_additional = True
    if z_dir != 1.0:
        is_additional = True
    if ifc.decenter: # FIXME this should be a transform
        is_additional = True
    
    out['ifc'] = ifc
    out['z_dir'] = z_dir
    out['clear_apertures'] = ifc.clear_apertures
    out['is_additional'] = is_additional
    return out


def dlo_interfaces(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, wvls, max_apertures, conjugate=1e10):
    # first path then others
    # element - gap - element -
    interfaces = [Interface(transmission_type=TransmissionType.DUMMY, 
                           max_aperture=max_apertures[0], 
                           geometry=Geom(geometry_type=GeometryType.SPHERICAL,
                                     cv=0.0,
                                     ec=1.0,
                                     a = np.zeros(MAX_ASPH_COEFF)),
                           additional_data=dict())]
    gaps = [Gap_wv(t=conjugate, n=np.ones_like(wvls))]
    parser = sr.SeqParser(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix)
    i = 1
    stop_idx = 0
    while True:
        eof, parts_count, c, t, n, v, s, ec, al, _ = parser.next()
        if eof:
            break
        surf_type = dict(s=GeometryType.SPHERICAL,
                         c=GeometryType.CONIC,
                         e=GeometryType.EVEN_POLY,
                         r=GeometryType.GENERAL_POLY)[sr.surface_type_from_coeffs(ec, al)]
        interfaces.append(Interface(transmission_type=TransmissionType.REFRACT,
                                    max_aperture=max_apertures[i],
                                    additional_data=dict(),
                                    geometry=Geom(geometry_type=surf_type,
                                                  cv=c,
                                                  ec=ec,
                                                  a=al)))
        # process air
        if n is None:
            n = 1.0
            v = 0.0
        
        if s is not None:
            stop_idx = i # ATTENTION, this may be different (off by one) than opm based routines
        
        ns = np.array([buchdal_2_n(n, v, wv_nm) for wv_nm in wvls])
        gaps.append(Gap_wv(t=t, n=ns))
        
        i += 1
    interfaces.append(Interface(max_aperture=max_apertures[-1], geometry=Geom(GeometryType.SPHERICAL, 0.0, 1.0, np.zeros(MAX_ASPH_COEFF)),
                                transmission_type=TransmissionType.DUMMY, additional_data=dict()))
        #parts.append((c, n, t, v, ec, al))
    return interfaces, gaps, stop_idx

REQEX_SEQ = re.compile("(c)(g)?(t)(s)?")

def seq_elements(seq):
    """
    returns the interface indices that are part of a cemented element,
    interface indices start from conjugate in path so first physical interface has index 1 (the same with gaps)
    
    assumption: seq always starts from cgt (from a glass)
    """
    
    pos = 0
    elements = []
    inside_glass = False
    glass_start = 0
    i = 0
    ag_indices = [0] # conjugate: we add trhat for compatibility, since we did that for opm-based models
    # may reorder and make more sensible indexing at some time
    while pos < len(seq): 
        match_res = re.match(REQEX_SEQ, seq[pos:])
        if match_res is None:
            raise ValueError("seq should be (cg?ts?)*")
        _, advance = match_res.span()
        if not inside_glass:
            if match_res.group(2) is not None: # there is glass - entering it
                glass_start = i
                inside_glass = True
        else:
            if match_res.group(2) is None: # no glass and I was inside one - exiting it
                # end element
                elements.append((glass_start, i))
                inside_glass = False
        if match_res.group(2) is None: # in any case (even if I never entered a glass) no glass -> air gap
            ag_indices.append(i+1) # +1 for conjugate at start
        pos += advance
        i += 1
    if inside_glass:
        raise ValueError("Started element and not finished")
    elements = [list(range(k+1, l+1+1)) for k,l in elements] # +1 for conjugate at start
    return elements, ag_indices



def dlo_params(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, epd, fovs, wvls, central_wvl_idx, conjugate=1e10):
    opm_max_fov = sr.model_from_parameters(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, epd, 
                                           wvls[central_wvl_idx], 
                                           fovs, conjugate=conjugate)
    # get analysis_result from opm
    if conjugate > 1e9:
        conjugate_type = "angle"
    else:
        conjugate_type = "height"
    ryu.setup_opm_fovsↆ(opm_max_fov, fovs, conjugate_type)
    max_apertures = sm_semidiameters(opm_max_fov.seq_model)
    global_parameters = opm_global_parameters(opm_max_fov)
    interfaces, gaps, stop_idx = dlo_interfaces(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, wvls, max_apertures, conjugate=conjugate)
    flds = [opm_field_of_view(opm_max_fov, fi) for fi in range(len(fovs))]
    transforms = [LocalTransform(rotation=np.identity(3), 
                                 translation=np.array([0.0, 0.0, g.t])) 
                  for g in gaps]
    path  = list(itertools.zip_longest(gaps, interfaces, transforms))
    
    stop_idx2 = opm_max_fov.seq_model.stop_surface    
    # path = sm_make_path(seq_model)
    exiting_interface = path[-2][1]
    assert path[-2][0] is not None, "unexpected state"
    last_gap = path[-2][0].t
    central_wvl = wvls[central_wvl_idx]
    # setup "pupil coords"
    
    flds_computed = [setup_pupil_coords(global_parameters, 
                                      path, 
                                      central_wvl, 
                                      central_wvl_idx, 
                                      global_parameters['foc'], 
                                      f, 
                                      last_gap, 
                                      exiting_interface, 
                                      stop_idx) for f in flds]
    return opm_max_fov, global_parameters, path, stop_idx2, flds, flds_computed


"""
element transform - per element
interface transform -per interface
+ z_dists
(global toggle) dec/rec and return
combined_transform
"""

def dlo_combined_forward_transforms(dists: List[float], 
                                    interface_transforms: List[LocalTransform], 
                                    trasf_type: TransformType) -> List[LocalTransform]:
    """
    inputs:
    interface_transforms (rot + trasl) for each interface, not including distance in the optical axis, and not including possible reverse transform at ray exit
    dists: distances between interfaces in the optical axis
    
    outputs:
    list of transforms to apply to rays during raytracing, can include reverse transforms after interfaces
    
    in raytracing transform[n] is applied before intersection with interface [n+1], so the last one is a dummy
    """

    r_after_prev = np.identity(3)
    t_after_prev = np.zeros(3)
    joined_transforms = []
    for i in range(len(interface_transforms)-1):
        t_orig = np.array([0., 0., dists[i]])

        t_orig += t_after_prev
        
        # get before [i]
        transf_before_next = interface_transforms[i+1]
        r_before_next = transf_before_next.rotation
        t_before_next = transf_before_next.translation
        t_orig += t_before_next
        
        t_orig = r_after_prev @ t_orig
        r_cascade = r_after_prev @ r_before_next

        joined_transforms.append(LocalTransform(rotation=r_cascade.T, # why take transpose? I don't know, see /home/tom/anaconda3/envs/py39/lib/python3.9/site-packages/rayoptics/seq/sequential.py:942
                                                translation=t_orig))
        
        # get after [i-1] (if to be reversed)
        if trasf_type == TransformType.ENTRANCE:
            r_after_prev = np.identity(3)
            t_after_prev = np.zeros(3)
        elif trasf_type == TransformType.ENTRANCE_EXIT_REV:
            r_after_prev = r_before_next.T
            t_after_prev = -t_before_next
        else:
            raise ValueError()
    return joined_transforms + [None]

# def forward_transform(s1, zdist, s2):
#     """ generate transform rotation and translation from
#         s1 coords to s2 coords """

#     # calculate origin of s2 wrt to s1
#     t_orig = np.array([0., 0., zdist])
#     r_after_s1 = r_before_s2 = None
#     if s1.decenter:
#         # get transformation info after s1
#         r_after_s1, t_after_s1 = s1.decenter.tform_after_surf()
#         t_orig += t_after_s1

#     if s2.decenter:
#         # get transformation info before s2
#         r_before_s2, t_before_s2 = s2.decenter.tform_before_surf()
#         t_orig += t_before_s2

#     r_cascade = np.identity(3)
#     if r_after_s1 is not None:
#         # rotate the origin of s2 around s1 "after" transformation
#         t_orig = r_after_s1.dot(t_orig)
#         r_cascade = r_after_s1
#         if r_before_s2 is not None:
#             r_cascade = r_after_s1.dot(r_before_s2)
#     elif r_before_s2 is not None:
#         r_cascade = r_before_s2

#     return r_cascade, t_orig


    # # get semidiameters from opm at max fov
    # # build the element sequence -> interface sequence, gap sequence
    # # return parameters, Interfaces, Gaps, FieldParams, FieldComputeds
    
    #     def compute_local_transforms(self, seq=None, step=1):
    #     """ Return forward surface coordinates (r.T, t) for each interface. """
    #     tfrms = []
    #     if seq is None:
    #         seq = itertools.zip_longest(self.ifcs[::step],
    #                                     self.gaps[::step])
    #     b4_ifc, b4_gap = before = next(seq)
    #     while before is not None:
    #         try:
    #             ifc, gap = after = next(seq)
    #         except StopIteration:
    #             tfrms.append((np.identity(3), np.array([0., 0., 0.])))
    #             break
    #         else:
    #             zdist = step*b4_gap.thi
    #             r, t = trns.forward_transform(b4_ifc, zdist, ifc)
    #             rt = r.transpose()
    #             tfrms.append((rt, t))
    #             before, b4_ifc, b4_gap = after, ifc, gap

    #     return tfrms


    # def tform_before_surf(self):
    #     if self.dtype != 'reverse':
    #         return self.rot_mat, self.dec
    #     else:
    #         return None, np.array([0., 0., 0.])

    # def tform_after_surf(self):
    #     if self.dtype == 'reverse' or self.dtype == 'dec and return':
    #         rt = self.rot_mat
    #         if self.rot_mat is not None:
    #             rt = self.rot_mat.transpose()
    #         return rt, -self.dec
    #     elif self.dtype == 'bend':
    #         return self.rot_mat, np.array([0., 0., 0.])
    #     else:
    #         return None, np.array([0., 0., 0.])

def dlo_elem_tilts_to_if_rotations(n_interfaces: int, 
                           elements: List[List[int]], 
                           tilts_elements: np.ndarray) -> List[np.ndarray]:
    """
    tilts for each element they apply to -> 
    rotation matrix for each interface they apply to (to be processed by dlo_combined_forward_transform)
    """
    # if return    
            #     rt = self.rot_mat
            # if self.rot_mat is not None:
            #     rt = self.rot_mat.transpose()
            # return rt, -self.dec
        
        
    rotations = [np.identity(3) for _ in range(n_interfaces + 2)] # + first and last interface
    for el, tilt in zip(elements, tilts_elements):
        rotation = euler2mat(-tilt[0]/180.*np.pi, -tilt[1]/180.*np.pi, tilt[2]/180.*np.pi)
        for e in el:
            rotations[e] = rotation 
    return rotations

def dlo_elem_translations_to_if_translations(n_interfaces: int, 
                           elements: List[List[int]], 
                           translations_elements: List[np.ndarray]):
    translations = [np.zeros(3) for _ in range(n_interfaces + 2)] # + first and last interface
    for el, tr in zip(elements, translations_elements):
        for e in el:
            translations[e] = tr 
    return translations

"""
"surf profile" (type of transmission, max aperture, geometry_type, cv, phase?, clear apertures?), 
gap_t, gap_n, dir, "trfm" = (t, tr)
decenter ?

"""

def forward_transform(s1, zdist, s2):
    """ generate transform rotation and translation from
        s1 coords to s2 coords """

    # calculate origin of s2 wrt to s1
    t_orig = np.array([0., 0., zdist])
    r_after_s1 = r_before_s2 = None
    if s1.decenter:
        # get transformation info after s1
        r_after_s1, t_after_s1 = s1.decenter.tform_after_surf()
        t_orig += t_after_s1

    if s2.decenter:
        # get transformation info before s2
        r_before_s2, t_before_s2 = s2.decenter.tform_before_surf()
        t_orig += t_before_s2

    r_cascade = np.identity(3)
    if r_after_s1 is not None:
        # rotate the origin of s2 around s1 "after" transformation
        t_orig = r_after_s1.dot(t_orig)
        r_cascade = r_after_s1
        if r_before_s2 is not None:
            r_cascade = r_after_s1.dot(r_before_s2)
    elif r_before_s2 is not None:
        r_cascade = r_before_s2

    return r_cascade, t_orig

def trace_raw(path_iterator: PathIterator, pt0, dir0, wvl, wl_idx,
              eps=1.0e-12, 
              check_apertures=False, 
              **kwargs) -> RayPkgMine:
    """ fundamental raytrace function

    Args:
        path: an iterator containing interfaces and gaps to be traced.
              for each iteration, the sequence or generator should return a
              list containing: **Intfc, Gap, Trfm, Index, Z_Dir**
        pt0: starting point in coords of first interface
        dir0: starting direction cosines in coords of first interface
        wl_idx: wavelength in nm
        eps: accuracy tolerance for surface intersection calculation
        check_apertures: if True, do point_inside() test on inc_pt


    Returns:
        (**ray**, **op_delta**, **wvl**)

        - **ray** is a list for each interface in **path** of these
          elements: [pt, after_dir, after_dst, normal]

            - pt: the intersection point of the ray
            - after_dir: the ray direction cosine following the interface
            - after_dst: the geometric distance to the next interface
            - normal: the surface normal at the intersection point

        - **op_delta** - optical path wrt equally inclined chords to the
          optical axis
        - **wvl** - wavelength (in nm) that the ray was traced in
    """
    ray = []

    first_surf = kwargs['first_surf']
    last_surf = kwargs['last_surf']

    def in_gap_range(gap_indx, include_last_surf=False):
        if first_surf == last_surf:
            return False
        if gap_indx < first_surf:
            return False
        if last_surf is None:
            return True
        else:
            return (gap_indx <= last_surf if include_last_surf 
                    else gap_indx < last_surf)

    def in_surface_range(s):
        if s < first_surf:
            return False
        if last_surf is None:
            return True
        elif s > last_surf:
            return False
        else:
            return True

    # trace object surface
    gap_0, interface_0, transform_0 = next(path_iterator)
    z_dir_0 = 1.0
    if interface_0.additional_data.get("is_additional", False):
        z_dir_0 = interface_0.additional_data['z_dir']
    #srf_obj = obj[mc.Intfc]
    dst_b4, pt_obj = intersect(interface_0.geometry.geometry_type, 
                               interface_0.geometry.cv, 
                               interface_0.geometry.ec, 
                               interface_0.geometry.a,
                               pt0, 
                               dir0, 
                               z_dir=z_dir_0,
                               eps=eps)
    #srf_obj.intersect(pt0, dir0, z_dir=obj[mc.Zdir])

    #before = obj
    before_pt = pt_obj
    before_dir = dir0
    before_normal = normal(interface_0.geometry.geometry_type, 
                           interface_0.geometry.cv, 
                           interface_0.geometry.ec, 
                           interface_0.geometry.a,
                           before_pt)
    tfrm_from_before = transform_0
    z_dir_before = z_dir_0
    gap_before = gap_0
    interface_before = interface_0

    op_delta = 0.0
    opl = 0.0
    surf = 0
    # loop of remaining surfaces in path
    while True:
        try:
            gap_after, interface_after, transform_after = next(path_iterator)
            assert gap_before is not None, "gap should be None only in the last interface which should be DUMMY"
            surf += 1

            rt, t = tfrm_from_before.rotation, tfrm_from_before.translation
            b4_pt, b4_dir = rt @ (before_pt - t), rt @ (before_dir)

            pp_dst = -np.dot(b4_pt,b4_dir)
            pp_pt_before = b4_pt + pp_dst*b4_dir

            z_dir_after = 1.0
            if interface_after.additional_data.get("is_additional", False):
                z_dir_after = interface_after.additional_data['z_dir']

            # intersect ray with profile
            pp_dst_intrsct, inc_pt = intersect(interface_after.geometry.geometry_type, 
                                                interface_after.geometry.cv, 
                                                interface_after.geometry.ec, 
                                                interface_after.geometry.a,
                                                pp_pt_before, 
                                                b4_dir, 
                                                z_dir=z_dir_before,
                                                eps=eps)

            dst_b4 = pp_dst + pp_dst_intrsct
            ray.append(RaySegMine(before_pt, before_dir, dst_b4, before_normal))

            if in_gap_range(surf-1):
                opl += gap_before.n[wl_idx] * dst_b4

            normal_vec = normal(interface_after.geometry.geometry_type, 
                                interface_after.geometry.cv, 
                                interface_after.geometry.ec, 
                                interface_after.geometry.a,
                                inc_pt)

            clear_apertures = []
            if interface_after.additional_data.get("is_additional", False):
                clear_apertures = interface_after.additional_data['clear_apertures']

            if check_apertures and in_surface_range(surf):
                if not point_inside(interface_after.max_aperture, inc_pt[0], inc_pt[1], clear_apertures):
                    raise TraceRayBlockedError(interface_after, inc_pt)

            # if the interface has a phase element, process that first
            if interface_after.additional_data.get("is_additional", False):
                if hasattr(interface_after.additional_data['ifc'], 'phase_element'):
                    assert gap_after is not None, "gap should be None only in the last interface which should be DUMMY"
                    doe_dir, phs = phase(interface_after.additional_data['ifc'], inc_pt, b4_dir, normal_vec, z_dir_before,
                                        wvl, gap_before.n[wl_idx], gap_after.n[wl_idx])
                    # the output of the phase element becomes the input for the
                    #  refraction/reflection calculation
                    b4_dir = doe_dir
                    op_delta += phs

            # refract or reflect ray at interface
            if interface_after.transmission_type == TransmissionType.REFLECT:
                after_dir = reflect(b4_dir, normal_vec)
            elif interface_after.transmission_type == TransmissionType.REFRACT:
                assert gap_after is not None, "gap should be None only in the last interface which should be DUMMY"
                after_dir = bend(b4_dir, normal_vec, gap_before.n[wl_idx], gap_after.n[wl_idx])
            elif interface_after.transmission_type == TransmissionType.DUMMY:
                after_dir = b4_dir
            else:  # no action, input becomes output
                after_dir = b4_dir

            before_pt = inc_pt
            before_normal = normal_vec
            before_dir = after_dir
            z_dir_before = z_dir_after
            tfrm_from_before = transform_after
            gap_before = gap_after
            interface_before = interface_after

        except TraceMissedSurfaceError as ray_miss:
            ray.append(RaySegMine(before_pt, before_dir, pp_dst, before_normal)) # type: ignore
            ray_miss.surf = surf
            ray_miss.ifc = interface_after # type: ignore
            ray_miss.prev_tfrm = tfrm_from_before
            ray_miss.ray_pkg = RayPkgMine(ray, opl, wvl)
            raise ray_miss

        except TraceTIRError as ray_tir:
            ray.append(RaySegMine(inc_pt, before_dir, 0.0, normal_vec)) # type: ignore
            ray_tir.surf = surf
            ray_tir.ray_pkg = RayPkgMine(ray, opl, wvl)
            raise ray_tir

        except TraceRayBlockedError as ray_blocked:
            ray.append(RaySegMine(inc_pt, before_dir, 0.0, normal_vec)) # type: ignore
            ray_blocked.surf = surf
            ray_blocked.ray_pkg = RayPkgMine(ray, opl, wvl)
            raise ray_blocked
            
        except TraceEvanescentRayError as ray_evn:
            ray.append(RaySegMine(inc_pt, before_dir, 0.0, normal_vec)) # type: ignore
            ray_evn.surf = surf
            ray_evn.ray_pkg = ray, opl, wvl
            raise ray_evn

        except StopIteration:
            ray.append(RaySegMine(inc_pt, after_dir, 0.0, normal_vec)) # type: ignore
            op_delta += opl
            break

    return RayPkgMine(ray, op_delta, wvl)

def sm_take_interfaces(sm):
    interfaces = [Interface(max_aperture=ifc.max_aperture, geometry=profile2geometry(ifc.profile), 
                            transmission_type=CORRESP_TTYPE[ifc.interact_mode], 
                            additional_data=get_ifc_additional_data(ifc, zdir)) 
                  for ifc, zdir in zip(sm.ifcs, sm.z_dir)]
    ifc_last = sm.ifcs[-1]
    interfaces.append(Interface(max_aperture=ifc_last.max_aperture, geometry=profile2geometry(ifc_last.profile), 
                            transmission_type=CORRESP_TTYPE[ifc_last.interact_mode], 
                            additional_data=get_ifc_additional_data(ifc_last, 1.0))) # ugly -- the 1.0 is just a placeholder for z_dir but it has no meaning -- besides this "last surface" existance is not assured so it could create a BUG 
    return interfaces


def sm_take_transforms(sm):
    return [LocalTransform(*trfm) for trfm in sm.lcl_tfrms]

def sm_semidiameters(sm):
    return [ifc.max_aperture for ifc in sm.ifcs]

def sm_take_gaps(sm):
    sm.rndx = sm.calc_ref_indices_for_spectrum(sm.wvlns)
    gaps = [Gap_wv(g.thi, np.array(n)) for (g,n) in zip(sm.gaps, sm.rndx)]
    return gaps

def sm_make_path(sm) -> Path:
    """ returns an iterable path tuple for a range in the sequential model

    Args:
        wl: wavelength in nm for path, defaults to central wavelength
        start: start of range
        stop: first value beyond the end of the range
        step: increment or stride of range

    Returns:
        (**ifcs, gaps, lcl_tfrms, rndx, z_dir**)
    """
    interfaces = sm_take_interfaces(sm) # ni
    transforms = sm_take_transforms(sm) # ni
    gaps = sm_take_gaps(sm) # ni-1, last will be None
    
    path = list(itertools.zip_longest(gaps, interfaces, transforms))
    return path

def trace(path: Path, pt0, dir0, wvl: float, wv_idx: int, **kwargs):
    """ fundamental raytrace function

    Args:
        seq_model: the sequential model to be traced
        pt0: starting point in coords of first interface
        dir0: starting direction cosines in coords of first interface
        wvl: wavelength in nm
        eps: accuracy tolerance for surface intersection calculation

    Returns:
        (**ray**, **op_delta**, **wvl**)

        - **ray** is a list for each interface in **path_pkg** of these
          elements: [pt, after_dir, after_dst, normal]

            - pt: the intersection point of the ray
            - after_dir: the ray direction cosine following the interface
            - after_dst: after_dst: the geometric distance to the next
              interface
            - normal: the surface normal at the intersection point

        - **op_delta** - optical path wrt equally inclined chords to the
          optical axis
        - **wvl** - wavelength (in nm) that the ray was traced in
    """
    path_iterator = iter(path)
    kwargs['first_surf'] = kwargs.get('first_surf', 1)
    kwargs['last_surf'] = kwargs.get('last_surf', len(path)-2)
    return trace_raw(path_iterator, pt0, dir0, wvl, wv_idx, **kwargs)


def trace_base(parameters, path: Path, pupil: np.ndarray, 
               wvl: float, wv_idx: int, fld: FieldParams, aim_pt: np.ndarray, apply_vignetting_flag=True, **kwargs):
    """Trace ray specified by relative aperture and field point.

    Args:
        opt_model: instance of :class:`~.OpticalModel` to trace
        pupil: relative pupil coordinates of ray
        fld: instance of :class:`~.Field`
        wvl: ray trace wavelength in nm
        **kwargs: keyword arguments

    Returns:
        (**ray**, **op_delta**, **wvl**)

        - **ray** is a list for each interface in **path_pkg** of these
          elements: [pt, after_dir, after_dst, normal]

            - pt: the intersection point of the ray
            - after_dir: the ray direction cosine following the interface
            - after_dst: after_dst: the geometric distance to the next
              interface
            - normal: the surface normal at the intersection point

        - **op_delta** - optical path wrt equally inclined chords to the
          optical axis
        - **wvl** - wavelength (in nm) that the ray was traced in
        
        finding chief ray
        
        
        tracing
        parameters['fld'].apply_vignetting(pupil)
        parameters['opm']['analysis_results']['parax_data'].fod
        parameters['opm'].optical_spec.obj_coords(parameters['fld'])
        parameters['fld'].apply_vignetting()
        intersect
        normal, trfm
        
    """
    vig_pupil = apply_vignetting(fld, pupil) if apply_vignetting_flag else pupil
    eprad = parameters['enp_radius']
    pt1 = np.array([eprad*vig_pupil[0]+aim_pt[0], eprad*vig_pupil[1]+aim_pt[1],
                    parameters['obj_dist']+parameters['enp_dist']])
    pt0 = obj_coords(fld, parameters['obj_dist'], parameters['enp_dist'],
                     parameters['red'], parameters['fld_is_relative'], parameters['relative_value'],
                     parameters['object_image'], parameters['height_angle'])
    dir0 = pt1 - pt0
    length = norm(dir0)
    dir0 = dir0/length
    z_dir_0 = 1.0
    interface_0 = path[0][1]
    if interface_0.additional_data.get("is_additional", False):
        z_dir_0 = interface_0.additional_data['z_dir']
    # To handle virtual object distances, always propagate from 
    #  the object in a positive Z direction.
    if dir0[2] * z_dir_0 < 0:
        dir0 = -dir0
    return trace(path, pt0, dir0, wvl, wv_idx, **kwargs)


def iterate_ray(parameters, path: Path, ifcx: int, xy_target: np.ndarray, wvl: float, wv_idx: int, fld: FieldParams):
    """ iterates a ray to xy_target on interface ifcx, returns aim points on
    the paraxial entrance pupil plane

    If idcx is None, i.e. a floating stop surface, returns xy_target.

    If the iteration fails, a TraceError will be raised
    
    TC: used here only for finding chief ray as far as I can tell
    """
    def y_stop_coordinate(y1, *args):
        path, ifcx, pt0, dist, wvl, y_target = args
        pt1 = np.array([0., y1, dist])
        dir0 = pt1 - pt0
        length = norm(dir0)
        dir0 = dir0/length
        try:
            ray_pkg = trace(path, pt0, dir0, wvl, wv_idx)
            ray = ray_pkg.ray
        except TraceMissedSurfaceError as ray_miss:
            ray = ray_miss.ray_pkg
            if ray_miss.surf <= ifcx:
                raise ray_miss
        except TraceTIRError as ray_tir:
            ray = ray_tir.ray_pkg
            if ray_tir.surf < ifcx:
                raise ray_tir
        except Exception:
            raise ValueError()
        y_ray = ray[ifcx].p[1] # type: ignore
#        print(y1, y_ray)
        return y_ray - y_target

    def surface_coordinate(coord, *args):
        path, ifcx, pt0, dist, wvl, target = args
        pt1 = np.array([coord[0], coord[1], dist])
        dir0 = pt1 - pt0
        length = norm(dir0)
        dir0 = dir0/length
        ray_pkg = trace(path, pt0, dir0, wvl, wv_idx)
        ray = ray_pkg.ray
        xy_ray = np.array([ray[ifcx].p[0], ray[ifcx].p[1]])
#        print(coord[0], coord[1], xy_ray[0], xy_ray[1])
        return xy_ray - target


    dist = parameters['obj_dist'] + parameters['enp_dist']

    pt0 = obj_coords(fld, parameters['obj_dist'], parameters['enp_dist'],
                     parameters['red'], parameters['fld_is_relative'], parameters['relative_value'],
                     parameters['object_image'], parameters['height_angle'])
    if ifcx is not None:
        if pt0[0] == 0.0 and xy_target[0] == 0.0:
            # do 1D iteration if field and target points are zero in x
            y_target = xy_target[1]
            # logging.captureWarnings(True)
            try:
                start_y, results = newton(y_stop_coordinate, 0.,
                                          args=(path, ifcx, pt0,
                                                dist, wvl, y_target),
                                          disp=False, full_output=True)
            except RuntimeError as rte:
                # if we come here, start_y is a RuntimeResults object
                # print(rte)
                start_y = results.root
            except TraceError:
                start_y = 0.0
            start_coords = np.array([0., start_y])
        else:
            # do 2D iteration. epsfcn is a parameter increment,
            #  make proportional to pupil radius
            try:
                start_coords = fsolve(surface_coordinate, np.array([0., 0.]),
                                      epsfcn=0.0001*parameters['enp_radius'],
                                      args=(path, ifcx, pt0, dist,
                                            wvl, xy_target))
            except TraceError:
                start_coords = np.array([0., 0.])
    else:  # floating stop surface - use entrance pupil for aiming
        start_coords = np.array([0., 0.]) + xy_target

    return start_coords

def aim_chief_ray(parameters, path: Path, fld: FieldParams, wvl: float, wv_idx: int, stop_idx: int):
    """ aim chief ray at center of stop surface and save results on **fld** 
    start ray 1e10 length units before the system (object distance for "infinite" conjugate), y=tan(field.y)*1e10
    where do I need to point the ray to reach 0.0 at the stop interface?
    Answer is given as the y-coordinate of pt1=(y, z) where z=(obj_dist+enp_dist) and the ray is aimed at
    dir ~ (pt1-pt0) from pt0 at the start
    """
    stop = stop_idx
    aim_pt = iterate_ray(parameters, path, stop, np.array([0., 0.]), wvl, wv_idx, fld)
    return aim_pt


def transform_after_surface(interface, ray_seg):
    """Transform ray_seg from interface to following seg.
    
    WARNING - not usable with dlo - so there is a BUG
    we just don't see it as long as this is called when no tilts are applied

    Args:
        interface: the :class:'~seq.interface.Interface' for the path sequence
        ray_seg: ray segment exiting from **interface**

    Returns:
        (**b4_pt**, **b4_dir**)

        - **b4_pt** - ray intersection pt wrt following seg
        - **b4_dir** - ray direction cosine wrt following seg
    """
    if interface.additional_data.get("is_additional", False):
        ifc = interface.additional_data['ifc']
        if ifc.decenter:
            # get transformation info after surf
            r, t = ifc.decenter.tform_after_surf()
            if r is None:
                b4_pt, b4_dir = (ray_seg[0] - t), ray_seg[1]
            else:
                rt = r.transpose()
                b4_pt, b4_dir = rt.dot(ray_seg[0] - t), rt.dot(ray_seg[1])
        else:
            b4_pt, b4_dir = ray_seg[0], ray_seg[1]
    else:
        b4_pt, b4_dir = ray_seg[0], ray_seg[1]

    return b4_pt, b4_dir

def transfer_to_exit_pupil(interface, ray_seg, exp_dst_parax):
    """Given the exiting interface and chief ray data, return exit pupil ray coords.

    Args:
        interface: the exiting :class:'~.Interface' for the path sequence
        ray_seg: ray segment exiting from **interface**
        exp_dst_parax: z distance to the paraxial exit pupil

    Returns:
        (**exp_pt**, **exp_dir**, **exp_dst**)

        - **exp_pt** - ray intersection with exit pupil plane
        - **exp_dir** - direction cosine of the ray in exit pupil space
        - **exp_dst** - distance from interface to exit pupil pt
    """
    b4_pt, b4_dir = transform_after_surface(interface, ray_seg)

    # h = b4_pt[0]**2 + b4_pt[1]**2
    # u = b4_dir[0]**2 + b4_dir[1]**2
    # handle field points in the YZ plane
    h = b4_pt[1]
    u = b4_dir[1]
    if abs(u) < 1e-14:
        exp_dst = exp_dst_parax
    else:
        # exp_dst = -np.sign(b4_dir[2])*sqrt(h/u)
        exp_dst = -h/u

    exp_pt = b4_pt + exp_dst*b4_dir
    exp_dir = b4_dir

    return exp_pt, exp_dir, exp_dst, interface, b4_pt, b4_dir


def trace_chief_ray(parameters, path: Path, wvl: float, wv_idx, fld: FieldParams, exiting_interface):
    """Trace a chief ray for fld and wvl, returning the ray_pkg and exit pupil segment.
    
    TC not sure why it calls trace_base directly and not trace_safe
    """
    cr = trace_base(parameters, path, np.zeros(2), wvl, wv_idx, fld, np.zeros(2))
    # op = rt.calc_optical_path(ray, opt_model.seq_model.path())

    # cr_exp_pt: E upper bar prime: pupil center for pencils from Q
    # cr_exp_pt, cr_b4_dir, cr_exp_dist
    exp_pt, exp_dir, exp_dst, interface, b4_pt, b4_dir = transfer_to_exit_pupil(exiting_interface,
                                                                                (cr.ray[-2].p,
                                                                                cr.ray[-2].d), parameters['exp_dist'])
    chief_ray = ChiefRayPkg(ray_pkg=cr,
                            exp_pt=exp_pt,
                            exp_dir=exp_dir,
                            exp_dst=exp_dst,
                            interface=interface,
                            b4_pt=b4_pt,
                            b4_dir=b4_dir)
    return chief_ray


def get_chief_ray_pkg(parameters, path: Path, wvl: float, wv_idx: int, fld: FieldParams, exiting_interface: Interface, stop_idx: int):
    """Get the chief ray package at **fld**, computing it if necessary.

    Args:
        opt_model: :class:`~.OpticalModel` instance
        fld: :class:`~.Field` point for wave aberration calculation
        wvl: wavelength of ray (nm)
        foc: defocus amount

    Returns:
        chief_ray_pkg: tuple of chief_ray, cr_exp_seg

            - chief_ray: chief_ray, chief_ray_op, wvl
            - cr_exp_seg: chief ray exit pupil segment (pt, dir, dist)

                - pt: chief ray intersection with exit pupil plane
                - dir: direction cosine of the chief ray in exit pupil space
                - dist: distance from interface to the exit pupil point

    """
    
    chief_ray_pkg = trace_chief_ray(parameters, path, wvl, wv_idx, fld, exiting_interface)
    return chief_ray_pkg

def calculate_reference_sphere(foc: float,
                               chief_ray_pkg: ChiefRayPkg, 
                               last_gap: float, 
                               image_pt_2d=None):
    """Compute the reference sphere for a defocussed image point at **fld**.

    Args:
        opt_model: :class:`~.OpticalModel` instance
        fld: :class:`~.Field` point for wave aberration calculation
        wvl: wavelength of ray (nm)
        foc: defocus amount
        chief_ray_pkg: input tuple of chief_ray, cr_exp_seg
        image_pt_2d: x, y image point in (defocussed) image plane, if None, use
                     the chief ray coordinate.

    Returns:
        ref_sphere: tuple of image_pt, ref_dir, ref_sphere_radius
    
    TC seems to be used only in for setting up pupil coords
    """
    cr = chief_ray_pkg.ray_pkg
    exp_pt = chief_ray_pkg.exp_pt
    # cr_exp_pt: E upper bar prime: pupil center for pencils from Q
    # cr_exp_pt, cr_b4_dir, cr_dst
    # cr_exp_pt = cr_exp_seg[mc.p]

    if image_pt_2d is None:
        # get distance along cr corresponding to a z shift of the defocus
        dist = foc / cr.ray[-1].d[2]
        image_pt = cr.ray[-1].p + dist*cr.ray[-1].d
    else:
        image_pt = np.array([image_pt_2d[0], image_pt_2d[1], foc])

    # get the image point wrt the final surface
    image_thi = last_gap
    img_pt = np.array(image_pt)
    img_pt[2] += image_thi

    # R' radius of reference sphere for O'
    ref_sphere_vec = img_pt - exp_pt
    ref_sphere_radius = np.linalg.norm(ref_sphere_vec)
    ref_dir = normalize(ref_sphere_vec)

    return RefSphere(image_pt=image_pt, ref_dir=ref_dir, ref_sphere_radius=ref_sphere_radius)


def setup_pupil_coords(parameters, path, wvl, wv_idx, foc, fld, last_gap, exiting_interface, stop_idx, image_pt=None):
    chief_ray_pkg = get_chief_ray_pkg(parameters, path, wvl, wv_idx, fld, exiting_interface, stop_idx)
    aim_pt = aim_chief_ray(parameters, path, fld, wvl=wvl, wv_idx=wv_idx, stop_idx=stop_idx)
    image_pt_2d = None if image_pt is None else image_pt[:2]
    ref_sphere = calculate_reference_sphere(foc,
                                            chief_ray_pkg,
                                            last_gap,
                                            image_pt_2d=image_pt_2d
                                            )
    return FieldComputed(chief_ray=chief_ray_pkg, ref_sphere=ref_sphere, aim_pt=aim_pt)


def trace_safe(parameters, path: Path, pupil: np.ndarray, wvl: float, wv_idx: int, fld: FieldParams, aim_pt: np.ndarray,
               output_filter, rayerr_filter, **kwargs) -> RayPkgMine:
    """Wrapper for trace_base that handles exceptions.
    
    Args:
        opt_model: :class:`~.OpticalModel` instance
        pupil: 2d vector of relative pupil coordinates
        fld: :class:`~.Field` point for wave aberration calculation
        wvl: wavelength of ray (nm)
        output_filter:

            - if None, append entire ray
            - if 'last', append the last ray segment only
            - else treat as callable and append the return value

        rayerr_filter:

            - if None, on ray error append nothing
            - if 'summary', append the exception without ray data
            - if 'full', append the exception with ray data up to error
            - else append nothing

    Returns:
        ray_result: see discussion of filters, above.

    """
    # use_named_tuples = kwargs.get('use_named_tuples', False)

    ray_result = None

    try:
        ray_pkg = trace_base(parameters, path, pupil, wvl, wv_idx, fld, aim_pt,
                                   **kwargs)
    except TraceError as rayerr:
        if rayerr_filter is None:
            pass
        elif rayerr_filter == 'full':
            ray_pkg = rayerr.ray_pkg
            ray, op_delta, wvl = ray_pkg.ray, ray_pkg.op, ray_pkg.wvl
            ray = [RaySegMine(*rs) for rs in ray]
            rayerr.ray_pkg = RayPkgMine(ray, op_delta, wvl)
            ray_result = rayerr
        elif rayerr_filter == 'summary':
            rayerr.ray_pkg = None
            ray_result = rayerr
        else:
            pass
    else:
        # if use_named_tuples:
        #     ray, op_delta, wvl = ray_pkg.ray, ray_pkg.op, ray_pkg.wvl
        #     ray = [RaySegMine(p=rs.p,
        #                       d=rs.d,
        #                       dst=rs.dst,
        #                       nrml=rs.nrml) for rs in ray]
        #     ray_pkg = RayPkgMine(ray, op_delta, wvl)

        if output_filter is None:
            ray_result = ray_pkg
        elif output_filter == 'last':
            ray, op_delta, wvl = ray_pkg.ray, ray_pkg.op, ray_pkg.wvl
            final_seg_pkg = RayPkgMine([ray[-1]], op_delta, wvl)
            ray_result = final_seg_pkg
        else:
            ray_result = output_filter(ray_pkg)

    return ray_result


def trace_grid_mine_trace(parameters, path: Path, grid_rng: Grid, wvl: float, wv_idx: int, fld: FieldParams, 
                          aim_pt: np.ndarray, img_filter=None,
               form='grid', append_if_none=True, **kwargs):
    output_filter = kwargs.get('output_filter', None)
    rayerr_filter = kwargs.get('rayerr_filter', None)
    start = grid_rng.start.copy()
    stop = grid_rng.stop.copy()
    num = grid_rng.rays
    step = np.array((stop - start)/(num - 1))
    grid = []
    for i in range(num):
        if form == 'list':
            working_grid = grid
        elif form == 'grid':
            grid_row = []
            working_grid = grid_row
        else:
            raise ValueError()

        for j in range(num):
            pupil = start
            ray_result = trace_safe(parameters, path, pupil, wvl, wv_idx, fld, aim_pt, 
                                    output_filter, rayerr_filter, 
                                    check_apertures=True, **kwargs)
            if ray_result is not None:
                if img_filter:
                    result = img_filter(pupil, ray_result)
                    working_grid.append(result)
                else:
                    working_grid.append([pupil[0], pupil[1], ray_result])
            else:  # ray outside pupil or failed
                if img_filter:
                    result = img_filter(pupil, None)
                    if result is not None or append_if_none:
                        working_grid.append(result)
                else:
                    if append_if_none:
                        working_grid.append([pupil[0], pupil[1], None])

            start[1] += step[1]
        if form == 'grid':
            grid.append(grid_row) # type: ignore
        start[0] += step[0]
        start[1] = grid_rng.start[1]
    return np.array(grid)



def opm_global_parameters(opm):
    # stuff for field of view
    fld_is_relative = opm.optical_spec.field_of_view.is_relative # False
    relative_value  = opm.optical_spec.field_of_view.value # 1.5 DOUBT what is it?
    #has_aim = hasattr(opm.optical_spec.field_of_view, 'aim_pt') and opm.optical_spec.field_of_view is not None 
    #aim_pt = opm.optical_spec.field_of_view.aim_pt if has_aim else np.array([0.0, 0.0])
    object_image = opm.optical_spec.field_of_view.key[1] # "object" (object/image, used in setup pupil coords)
    height_angle = opm.optical_spec.field_of_view.key[2] # "angle" (height/angle, used in setup pupil coords)
    
    # parax data (analysis results)
    obj_dist = opm['ar']['parax_data'].fod.obj_dist
    enp_dist = opm['ar']['parax_data'].fod.enp_dist
    enp_radius = opm['ar']['parax_data'].fod.enp_radius
    exp_dist = opm['ar']['parax_data'].fod.exp_dist
    red = opm['ar']['parax_data'].fod.red # used in setup pupil coords when object_image == "image"
    
    # fld contains x,y, vlx,vly, vux, vuy, chief_ray, ref_sphere

    foc = opm.optical_spec.defocus.get_focus()
    parameters = dict(
        # opm=seq_model.opt_model, sm=seq_model,
                      fld_is_relative=fld_is_relative, relative_value=relative_value, obj_dist=obj_dist, exp_dist=exp_dist,
                      enp_dist=enp_dist, red=red, object_image=object_image, height_angle=height_angle, enp_radius=enp_radius, foc=foc)
    return parameters

def opm_field_of_view(opm, fi):
    osp = opm.optical_spec
    fld = osp.field_of_view.fields[fi]
    fld_new = FieldParams(field_x=fld.x,
                          field_y=fld.y,
                          vlx=fld.vlx,
                          vly=fld.vly,
                          vux=fld.vux,
                          vuy=fld.vuy)
    return fld_new

def opm_all(struct, epd, max_fov):
    # create opm
    
    # take all params
    
    # take fields of view
    
    # take all semidiameters
    pass

def trace_grid_mine_seq_1params(seq_model, fi, wl=None, num_rays=21,
                append_if_none=True, **kwargs):
    parameters = opm_global_parameters(seq_model.opt_model)
    osp = seq_model.opt_model.optical_spec
    wvls = osp.spectral_region
    rc = wvls.render_colors
    central_wvl = seq_model.central_wavelength()
    wv_list = wvls.wavelengths if wl is None else [central_wvl]
    central_wvl_idx = seq_model.index_for_wavelength(central_wvl)
    fld_new = opm_field_of_view(seq_model.opt_model, fi)
    path = sm_make_path(seq_model)
    exiting_interface = path[-2][1]
    assert path[-2][0] is not None, "unexpected state"
    last_gap = path[-2][0].t
    stop_idx = seq_model.stop_surface    
    fld_computed = setup_pupil_coords(parameters, 
                                      path, 
                                      central_wvl, 
                                      central_wvl_idx, 
                                      parameters['foc'], 
                                      fld_new, 
                                      last_gap, 
                                      exiting_interface, 
                                      stop_idx)
    grid_start = np.array([-1., -1.])
    grid_stop = np.array([1., 1.])
    grid_def = Grid(grid_start, grid_stop, num_rays)
    return parameters, grid_def, fld_new, fld_computed, wv_list

def trace_grid_mine_seq_wparams(seq_model,parameters, grid_def: Grid, 
                                fld_new: FieldParams, 
                                fld_computed: FieldComputed, 
                                wv_list, fct, form='grid', append_if_none=True, **kwargs):
    path = sm_make_path(seq_model)
    grids = []
    for wi, wvl in enumerate(wv_list):
        grid = trace_grid_mine_trace(parameters, path, grid_def, wvl, wi, fld_new, fld_computed.aim_pt,
                                    form=form, append_if_none=append_if_none,
                                    img_filter=lambda p, ray_pkg:
                                    fct(p, wi, ray_pkg, fld_new, fld_computed, wvl, parameters['foc']),
                                    **kwargs)
        grids.append(grid)
    
    return grids, None
    

def trace_grid_mine_seq(seq_model, fct, fi, wl=None, num_rays=21, form='grid',
                append_if_none=True, **kwargs):
    # kwargs: first_surf, last_surf, use_named_tuples, output_filter, rayerr_filter
    """ fct is applied to the raw grid and returned as a grid  """
    parameters = opm_global_parameters(seq_model.opt_model)
    osp = seq_model.opt_model.optical_spec
    wvls = osp.spectral_region
    rc = wvls.render_colors
    central_wvl = seq_model.central_wavelength()
    wv_list = wvls.wavelengths if wl is None else [central_wvl]
    central_wvl_idx = seq_model.index_for_wavelength(central_wvl)
    
    fld_new = opm_field_of_view(seq_model.opt_model, fi)
    # foc = osp.defocus.get_focus()
    
    # stuff for field of view

    # fld contains x,y, vlx,vly, vux, vuy, chief_ray, ref_sphere
    #parameters['sm'] = seq_model # z_dir[0], stop_surface, path
    stop_idx = seq_model.stop_surface    
    path = sm_make_path(seq_model)
    exiting_interface = path[-2][1]
    assert path[-2][0] is not None, "unexpected state"
    last_gap = path[-2][0].t
    # setup "pupil coords"
    fld_computed = setup_pupil_coords(parameters, 
                                      path, 
                                      central_wvl, 
                                      central_wvl_idx, 
                                      parameters['foc'], 
                                      fld_new, 
                                      last_gap, 
                                      exiting_interface, 
                                      stop_idx)
    
    # trace grid
    grids = []
    grid_start = np.array([-1., -1.])
    grid_stop = np.array([1., 1.])
    grid_def = Grid(grid_start, grid_stop, num_rays)
    for wi, wvl in enumerate(wv_list):
        grid = trace_grid_mine_trace(parameters, path, grid_def, wvl, wi, fld_new, fld_computed.aim_pt,
                                    form=form, append_if_none=append_if_none,
                                    img_filter=lambda p, ray_pkg:
                                    fct(p, wi, ray_pkg, fld_new, fld_computed, wvl, parameters['foc']),
                                    **kwargs)
        grids.append(grid)
    
    return grids, rc

def trace_grid_mine(fct, parameters, 
                    path: Path, 
                    field: FieldParams, 
                    field_computed: FieldComputed, 
                    wvls: typing.Sequence[float], 
                    form, 
                    num_rays=21):
    # trace grid
    grids = []
    grid_start = np.array([-1., -1.])
    grid_stop = np.array([1., 1.])
    grid_def = Grid(grid_start, grid_stop, num_rays)
    for wi, wvl in enumerate(wvls):
        grid = trace_grid_mine_trace(parameters, path, grid_def, wvl, wi, field, field_computed.aim_pt,
                                    form=form, append_if_none=True,
                                    img_filter=lambda p, ray_pkg:
                                    fct(p, wi, ray_pkg, field, field_computed, wvl, parameters['foc']))
        grids.append(grid)
    
    return grids


def spot_masked_mine_noseq(num_rays, parameters, path, field, field_computed, wvls, center):
    """
    get spot diagram for object for one fov
    returns list of spot diagrams, one for each wavelength that is defined for the model
    """

    def spot(p, wi, ray_pkg, fld, fld_computed, wvl, foc):
        if ray_pkg is not None:
            image_pt = fld_computed.ref_sphere.image_pt
            ray = ray_pkg.ray # ray_pkg
            dist = foc / ray[-1].d[2]
            defocused_pt = ray[-1].p + dist*ray[-1].d
            if center == "ray":
                t_abr = defocused_pt - image_pt
            elif center == "zero":
                t_abr = defocused_pt
            else:
                raise ValueError()
            return np.array([t_abr[0], t_abr[1]])
        else:
            return np.full([2], np.nan)

    grids  = trace_grid_mine(spot, parameters, path, field, field_computed, wvls, form="list", num_rays=num_rays)
    grids = ryu.treat_nones(grids) # grid per wl
    return grids

def spot_masked_mine_noseq_mask(num_rays, parameters, path, field, field_computed, wvls, mask_width, center):
    sp = spot_masked_mine_noseq(num_rays, parameters, path, field, field_computed, wvls, center)
    X, Y = np.mgrid[0:num_rays, 0:num_rays]
    X, Y = X.flatten(), Y.flatten()
    criterion = lambda x_, y_: (x_ - (num_rays-1)/2)**2 + (y_ - (num_rays-1)/2)**2 <= (num_rays/2 - mask_width)**2
    mask = criterion(X,Y)
    masked_sp = sp[:, mask, :]
    return X[mask], Y[mask], masked_sp


def spot_model_mine(opt_model, num_rays, fov_idx, center):
    """
    get spot diagram for object for one fov
    returns list of spot diagrams, one for each wavelength that is defined for the model
    """
    seq_model = opt_model.seq_model
    osp = opt_model.optical_spec

    def spot(p, wi, ray_pkg, fld, fld_computed, wvl, foc):
        if ray_pkg is not None:
            image_pt = fld_computed.ref_sphere.image_pt
            ray = ray_pkg.ray # ray_pkg
            dist = foc / ray[-1].d[2]
            defocused_pt = ray[-1].p + dist*ray[-1].d
            if center == "ray":
                t_abr = defocused_pt - image_pt
            elif center == "zero":
                t_abr = defocused_pt
            else:
                raise ValueError()
            return np.array([t_abr[0], t_abr[1]])
        else:
            return np.full([2], np.nan)

    grids, rc  = trace_grid_mine_seq(seq_model, spot, fov_idx, num_rays=num_rays, form='list', append_if_none=True)
    grids = ryu.treat_nones(grids)
    return grids


def spot_model_mine_wparams(opt_model, num_rays, fov_idx, center, parameters, grid_def, fld_new, fld_computed, wv_list):
    """
    get spot diagram for object for one fov
    returns list of spot diagrams, one for each wavelength that is defined for the model
    """
    seq_model = opt_model.seq_model
    osp = opt_model.optical_spec

    def spot(p, wi, ray_pkg, fld, fld_computed, wvl, foc):
        if ray_pkg is not None:
            image_pt = fld_computed.ref_sphere.image_pt
            ray = ray_pkg.ray # ray_pkg
            dist = foc / ray[-1].d[2]
            defocused_pt = ray[-1].p + dist*ray[-1].d
            if center == "ray":
                t_abr = defocused_pt - image_pt
            elif center == "zero":
                t_abr = defocused_pt
            else:
                raise ValueError()
            return np.array([t_abr[0], t_abr[1]])
        else:
            return np.full([2], np.nan)

    grids, rc  = trace_grid_mine_seq_wparams(seq_model, parameters, grid_def, fld_new, fld_computed, wv_list, spot, num_rays=num_rays, form='list', append_if_none=True)
    grids = ryu.treat_nones(grids)
    return grids

def spot_masked_mine(opt_model, num_rays, fov_idx, mask_width, center):
    """
    spot_model sends a square grid of rays and many do not pass the lens 
    this function ignores all rays outside of a circle inscribed in the square is masked so that all the rays outside of
    """
    sp = spot_model_mine(opt_model, num_rays, fov_idx, center)
    X, Y = np.mgrid[0:num_rays, 0:num_rays]
    X, Y = X.flatten(), Y.flatten()
    criterion = lambda x_, y_: (x_ - (num_rays-1)/2)**2 + (y_ - (num_rays-1)/2)**2 <= (num_rays/2 - mask_width)**2
    mask = criterion(X,Y)
    masked_sp = sp[:, mask, :]
    return X[mask], Y[mask], masked_sp

def spot_masked_mine_1params(opt_model, num_rays, fov_idx):
    """
    parameters for faster run
    """
    parameters, grid_def, fld_new, fld_computed, wv_list = trace_grid_mine_seq_1params(opt_model.seq_model, fov_idx, num_rays=num_rays)
    return parameters, grid_def, fld_new, fld_computed, wv_list

def spot_masked_mine_w1params(opt_model, num_rays, fov_idx, mask_width, center, parameters, grid_def, fld_new, fld_computed, wv_list):
    """
    spot_model sends a square grid of rays and many do not pass the lens 
    this function ignores all rays outside of a circle inscribed in the square is masked so that all the rays outside of
    """
    sp = spot_model_mine_wparams(opt_model, num_rays, fov_idx, center, parameters, grid_def, fld_new, fld_computed, wv_list)
    X, Y = np.mgrid[0:num_rays, 0:num_rays]
    X, Y = X.flatten(), Y.flatten()
    criterion = lambda x_, y_: (x_ - (num_rays-1)/2)**2 + (y_ - (num_rays-1)/2)**2 <= (num_rays/2 - mask_width)**2
    mask = criterion(X,Y)
    masked_sp = sp[:, mask, :]
    return X[mask], Y[mask], masked_sp