import typing
from dataset_generation.struct_data import RaySegMine, RayPkgMine, TransmissionType
from dataset_generation.rayoptics_mine import intersect, normal, point_inside, bend, TraceRayBlockedError, TraceMissedSurfaceError, TraceTIRError, Gap_wv, Interface
import numpy as np
from dataclasses import dataclass


@dataclass
class AffineTransform(object):
    """ Transform of the type (x -> Rx + t)
    it could be a single 4x4 matrix but I still don't have experience with that
    so I separate rotation and traslation and write custom methods for chaining and inverting transforms
    """
    R: np.ndarray
    t: np.ndarray
    
    @classmethod
    def identity(cls):
        return AffineTransform(np.identity(3), np.zeros(3))
    
    def inverse(self):
        invR = self.R.T
        invt = -invR @ self.t
        return AffineTransform(invR, invt)
    
    def chain_right(self, right: "AffineTransform"):
        chainR = self.R @ right.R
        chaint = self.t + self.R @ right.t
        return AffineTransform(chainR, chaint)
    
    def apply_point(self, vector: np.ndarray):
        """ rotate and translate """
        return self.R @ vector + self.t
    
    def apply_dir(self, dir_vec: np.ndarray):
        return self.R @ dir_vec


Path = typing.List[typing.Tuple[Gap_wv, Interface, AffineTransform]]

def apply_transform(local_transform: AffineTransform, p: np.ndarray, d: np.ndarray):
    p_new, d_new = local_transform.apply_point(p), local_transform.apply_dir(d)
    return p_new, d_new


def trace_raw_bare(path: Path, pt0: np.ndarray, dir0: np.ndarray, wvl: float, wl_idx: int,
                    eps=1.0e-12, 
                    check_apertures=False) -> RayPkgMine:
    """ fundamental raytrace function only with the stuff that we need
    
    see trace_raw in rayoptics_mine
    
    path[i]: interface[i], transform to apply AFTER it, and gap/index to travel AFTER it
    
    path[0] is (dummy) first interface with cv==0.0
    path[1] is first surface to intersect with
    path[-2] is last interface to intersect with
    path[-1] is (dummy) last interface with cv==0.0?
    """
    ray = []

    last_surf = len(path) - 2

    # trace object surface
    gap_0, _, transform_0 = path[0]

    dst_b4 = 0.0
    pt_obj = pt0

    before_pt_ref_prev = pt_obj
    before_dir_ref_prev = dir0
    before_normal_ref_prev = np.array([-0.0, -0.0, 1.0]) # dummy normal for first interface
    transform_prev2surf = transform_0
    gap_before = gap_0

    op_delta = 0.0
    # loop of remaining surfaces in path
    for surf in range(1, len(path)):
        try:
            gap_after, interface_surf, transform_after = path[surf]
            assert gap_before is not None, "gap should be None only in the last interface which should be DUMMY"

            # transform and propagate from path[surf-1]
            before_pt_ref_surf, before_dir_ref_surf = apply_transform(transform_prev2surf, 
                                                                      before_pt_ref_prev, 
                                                                      before_dir_ref_prev)

            pp_dst = -np.dot(before_pt_ref_surf, before_dir_ref_surf)
            pp_pt_before_ref_surf = before_pt_ref_surf + pp_dst*before_dir_ref_surf

            # intersect ray with profile from path[surf]
            pp_dst_intrsct, inc_pt = intersect(interface_surf.geometry.geometry_type, 
                                                interface_surf.geometry.cv, 
                                                interface_surf.geometry.ec, 
                                                interface_surf.geometry.a,
                                                pp_pt_before_ref_surf, 
                                                before_dir_ref_surf, 
                                                z_dir=1.0,
                                                eps=eps)

            dst_b4 = pp_dst + pp_dst_intrsct
            
            # ray_segment[i] (here `surf == i+1`, `i == surf-1`):
            # point of intersect with interface[i] <ref. system of interface[i]>
            # direction at intersection with interface[i] <ref. system of interface[i]>
            # distance prop. inside gap[i] (gap after interface[i]) until intersection with interface [i+1] / for last one, `i==len(path)-1` it's 0.0
            # normal at intersect with interface[i] <ref. system of interface[i]>
            ray.append(RaySegMine(before_pt_ref_prev, before_dir_ref_prev, dst_b4, before_normal_ref_prev))

            normal_vec_ref_surf = normal(interface_surf.geometry.geometry_type, 
                                interface_surf.geometry.cv, 
                                interface_surf.geometry.ec, 
                                interface_surf.geometry.a,
                                inc_pt)

            if check_apertures and surf <= last_surf:
                if not point_inside(interface_surf.max_aperture, inc_pt[0], inc_pt[1], []):
                    raise TraceRayBlockedError(interface_surf, inc_pt)

            # bend w. profile from path[surf] (can be dummy for last)
            if interface_surf.transmission_type == TransmissionType.REFRACT:
                assert gap_after is not None, "unexpected state"
                after_dir = bend(before_dir_ref_surf, normal_vec_ref_surf, gap_before.n[wl_idx], gap_after.n[wl_idx])
            elif interface_surf.transmission_type == TransmissionType.DUMMY:
                after_dir = before_dir_ref_surf
            else:
                raise ValueError()

            before_pt_ref_prev = inc_pt
            before_normal_ref_prev = normal_vec_ref_surf
            before_dir_ref_prev = after_dir
            transform_prev2surf = transform_after
            gap_before = gap_after

        except TraceMissedSurfaceError : # no solution in intersection
            raise ValueError("ray missed")
        except TraceTIRError: # total internal reflection in `bend`
            raise ValueError("total internal reflection")
        except TraceRayBlockedError: # blocked in aperture
            raise ValueError("ray blocked")
        
    ray.append(RaySegMine(before_pt_ref_prev, before_dir_ref_prev, 0.0, before_normal_ref_prev)) # last one

    return RayPkgMine(ray, op_delta, wvl)



def trace_bare(path: Path, pt0, dir0, wvl: float, wv_idx: int, **kw):
    return trace_raw_bare(path, pt0, dir0, wvl, wv_idx, **kw)