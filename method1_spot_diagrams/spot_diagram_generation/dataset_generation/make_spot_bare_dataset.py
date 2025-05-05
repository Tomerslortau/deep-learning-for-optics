import common as common
import analysis_rt as art
import rayoptics_bare as rb
from rayoptics_mine import dlo_interfaces, Gap_wv, seq_elements, sag
import numpy as np
import typing
import pickle
import argparse
from dataclasses import dataclass
import copy
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append('/home/fodl/tomerslor/dloptics/spot_diagrams_generation/DiffOptics')
import DiffOptics.diffoptics as do
"""
system state:
opm_max_fov, global_parameters, path (has interface sizes), stop_idx2 (for computing pupil), flds, flds_computed

should be
interfaces_w_sizes + gaps -> find stop -> find epd

from dataclasses import dataclass
@dataclass

"""

@dataclass
class PartialSpot(object):
    idx_before: int # index of interface before measuring plane, 0: conjugate
    z_coordinate: float


def is_coordinate_present(ray: rb.RayPkgMine, partial_spot: PartialSpot, loc2glob):
    # every coordinate is in the ref of its surface
    if len(ray.ray) <= (partial_spot.idx_before+2):
        return False
    intersect_pt_before = ray.ray[partial_spot.idx_before+1].p
    intersect_pt_after = ray.ray[partial_spot.idx_before+2].p
    intersect_d = ray.ray[partial_spot.idx_before+1].d
    p_global_before = loc2glob[partial_spot.idx_before].apply_point(intersect_pt_before)
    p_global_after = loc2glob[partial_spot.idx_before+1].apply_point(intersect_pt_after)
    d_global = loc2glob[partial_spot.idx_before].apply_dir(intersect_d)
    if p_global_before[2] > partial_spot.z_coordinate:
        return False
    if p_global_after[2] < partial_spot.z_coordinate:
        return False
    if d_global[2] <= 0.0:
        return False
    return True
    # check z < partial_spot

# output d too
def extrapolate_coordinate(ray: rb.RayPkgMine, partial_spot: PartialSpot, loc2glob, direction=False):
    intersect_pt_before = ray.ray[partial_spot.idx_before+1].p
    intersect_d = ray.ray[partial_spot.idx_before+1].d
    p_global_before = loc2glob[partial_spot.idx_before].apply_point(intersect_pt_before)
    d_global = loc2glob[partial_spot.idx_before].apply_dir(intersect_d)
    t = (partial_spot.z_coordinate - p_global_before[2])/d_global[2]
    p_intersect = p_global_before + t*d_global
    return p_intersect, d_global


def rot_mat(rot_x_deg, rot_y_deg, rot_z_deg):
    rot_x, rot_y, rot_z = [rot/180.0 * np.pi for rot in (rot_x_deg, rot_y_deg, rot_z_deg)]
    R_z = np.zeros((3, 3))
    R_z[0, 0] = np.cos(rot_z)
    R_z[0, 1] = -np.sin(rot_z)
    R_z[1, 0] = np.sin(rot_z)
    R_z[1, 1] = np.cos(rot_z)
    R_z[2, 2] = 1.0
    R_y = np.zeros((3, 3))
    R_y[0, 0] = np.cos(rot_y)
    R_y[0, 2] = np.sin(rot_y)
    R_y[2, 0] = -np.sin(rot_y)
    R_y[2, 2] = np.cos(rot_y)
    R_y[1, 1] = 1.0
    R_x = np.zeros((3, 3))
    R_x[1, 1] = np.cos(rot_x)
    R_x[1, 2] = -np.sin(rot_x)
    R_x[2, 1] = np.sin(rot_x)
    R_x[2, 2] = np.cos(rot_x)
    R_x[0, 0] = 1.0
    return R_x @ R_y @ R_z

def generate_local_transforms(t_list, elements):
    """
    elements: indices (starting from 1!) of interfaces for each element

    returns N_interfaces coord transforms (interface <-> first interface of element)

    for each iterface in an element its C.S. w.r.t. the element C.S.

    len(path) = 1 (conjugate) + N_interfaces + 1 (dummy, end)
    len(t_list) = `N_interfaces`

    there are `N_interfaces` physical interfaces and they correspond to elements
    in t_list there are the distances *after* each of them
    here instead we take the distance from the first interface in an element *to* them
    """
    num_physical_interfaces = len(t_list)
    el2loc_coords = [
        rb.AffineTransform.identity() for _ in range(num_physical_interfaces)
    ]
    loc2el_coords = [
        rb.AffineTransform.identity() for _ in range(num_physical_interfaces)
    ]
    for el in elements:
        idx = el[0] - 1  # -1 because conjugate is considered idx 0 in elements
        loc2el_coords[idx] = rb.AffineTransform.identity()
        t = 0.0
        for idx in el[1:]:
            idx -= 1  # -1 because conjugate is considered idx 0 in elements
            t += t_list[
                idx - 1
            ]  # take the displacement after the interface before (other -1)
            loc2el_coords[idx] = rb.AffineTransform.identity()
            loc2el_coords[idx].t[2] = t
    for i, tr in enumerate(loc2el_coords):
        assert tr is not None
        el2loc_coords[i] = tr.inverse()
    return el2loc_coords, loc2el_coords


def generate_all_transforms(conjugate, t_list, elements, loc2el_coords, faults, last_disp_zero=True, do_rotz=True):
    """ "Global" CS is the conjugate one
    transform GCS <-> el f.e. element
    GCS <-> interface f.e. interface
    interface -> next interface f.e. interface, including conjugate -> f.e. but excluding last interface -> sensor

    *_coords: means those matrices transform the coordinates of a vector from one system to another
    """
    num_physical_interfaces = len(t_list)
    num_elements = len(elements)

    glob2el_coords: typing.Iterable[typing.Any] = [None] * num_elements
    el2glob_coords: typing.Iterable[typing.Any] = [None] * num_elements

    loc2glob_coords: typing.Iterable[typing.Any] = [None] * num_physical_interfaces
    glob2loc_coords: typing.Iterable[typing.Any] = [None] * num_physical_interfaces

    path_loc2next_coords: typing.Iterable[typing.Any] = [None] * num_physical_interfaces

    # we get dim check for free by copying arguments into [:]
    dz = np.zeros(num_elements)
    if last_disp_zero:
        dz[:-1] = faults.get("displacements", 0.0)  # last is always 0 in our model
    else:
        dz[:] = faults.get("displacements", 0.0)
    dxdy = np.zeros((num_elements, 2))
    dxdy[:,:] = faults.get("dxdy", 0.0) 
    tilts = np.zeros((num_elements, 3))
    if do_rotz:
        tilts[:,:] = faults.get("tilts", 0.0)
    else:
        tilts[:,:2] = faults.get("tilts", 0.0)

    accumulated_dist = conjugate
    for idx_el, el in enumerate(elements):
        dz_el = dz[idx_el]
        dx_el, dy_el = dxdy[idx_el]
        theta_x_el, theta_y_el, theta_z_el = tilts[idx_el]

        translation = np.zeros(3)
        translation[0] = dx_el
        translation[1] = dy_el
        translation[2] = dz_el + accumulated_dist
        R = rot_mat(theta_x_el, theta_y_el, theta_z_el)

        el2glob_coords[idx_el] = rb.AffineTransform(R, translation)
        glob2el_coords[idx_el] = el2glob_coords[idx_el].inverse()
        
        accumulated_dist += sum(
            [t_list[i - 1] for i in el]
        )  # -1 because conjugate is considered idx 0 in elements

    for idx_el, el in enumerate(elements):
        for idx in el:
            loc2glob_coords[idx - 1] = el2glob_coords[idx_el].chain_right(
                loc2el_coords[idx - 1]
            )  # -1 because conjugate is considered idx 0 in elements
            glob2loc_coords[idx - 1] = loc2glob_coords[
                idx - 1
            ].inverse()  # -1 because conjugate is considered idx 0 in elements

    conjugate2first = glob2loc_coords[0]
    path_loc2next_coords[0] = conjugate2first
    for idx in range(len(t_list) - 1):
        path_loc2next_coords[idx + 1] = glob2loc_coords[idx + 1].chain_right(
            loc2glob_coords[idx]
        )

    return (
        glob2el_coords,
        el2glob_coords,
        loc2glob_coords,
        glob2loc_coords,
        path_loc2next_coords,
    )


def sensor_transform(conjugate, t_list, position, lastloc2glob):
    global_sensor_t = conjugate + sum(t_list) + position
    sensor2glob = rb.AffineTransform.identity()
    sensor2glob.t[2] = global_sensor_t
    glob2sensor = sensor2glob.inverse()
    lastloc2sensor = glob2sensor.chain_right(lastloc2glob)
    return lastloc2sensor



def check_feasibility(struct_w_sd, obj_distance, p_theta: common.PTheta, wvl, δangle):
    path_rt, _, _ = art.model_from_parameters_sizes_rt(
        **struct_w_sd, wl_nm=wvl, obj_distance=obj_distance, verbose=False
    )
    max_height = art.rt_max_height(path_rt)
    #print(f"{p_theta.p} max {max_height}")
    assert p_theta.p < max_height
    min_angle, max_angle = art.rt_max_dirs(path_rt, p_theta.p)
    #print(f"{p_theta.ϑ_rad} ± {δangle/2} max {max_angle} min {min_angle}")
    assert p_theta.ϑ_rad + δangle / 2 < max_angle
    assert p_theta.ϑ_rad - δangle / 2 > min_angle

    
def mask_spot(sp, num_rays, mask_width):
    """
    sp: {Nr, Nr, 2}
    spot_model sends a square grid of rays and many do not pass the lens
    this function ignores all rays outside of a circle inscribed in the square is masked so that all the rays outside of
    """
    X, Y = np.mgrid[0:num_rays, 0:num_rays]
    X, Y = X.flatten(), Y.flatten()
    criterion = (
        lambda x_, y_: (x_ - (num_rays - 1) / 2) ** 2 + (y_ - (num_rays - 1) / 2) ** 2
        <= (num_rays / 2 - mask_width) ** 2
    )
    mask = criterion(X, Y)
    masked_sp = sp.reshape(-1, 2)[mask, :]
    return X[mask], Y[mask], masked_sp


def trace(path_dlo, wvl_nm, wvl_idx, ptheta: common.PTheta, δangle, Nangle, loc2glob, keep_dirs=False, debug=False):
    ϑs = np.linspace(ptheta.ϑ_rad - δangle / 2, ptheta.ϑ_rad + δangle / 2, Nangle)
    φs = np.linspace(-δangle / 2, δangle / 2, Nangle)  # to change

    Nc = 5 if keep_dirs else 2
    spot = np.zeros((Nangle, Nangle, Nc))
    for i in range(Nangle):
        for j in range(Nangle):
            ϑ = ϑs[i]
            φ = φs[j]
            dir = art.polar_coords(ϑ, φ)
            p0 = np.zeros(3)
            p0[1] = ptheta.p
            try:
                raypack = rb.trace_bare(
                    path_dlo, p0, dir, wvl_nm, wvl_idx, check_apertures=True
                )
                spot[i, j, :2] = raypack.ray[-1].p[:2]
                if keep_dirs:
                    d_global = loc2glob[-1].apply_dir(raypack.ray[-1].d)
                    spot[i, j, 2:5] = d_global
            except ValueError as ray_miss:
                if debug:
                    print(ray_miss)
                spot[i, j, :] = np.nan
    return spot

def trace_from_list(path_dlo, wvl_nm, wvl_idx, p0s, dirs, loc2glob, debug=False, keep_dirs=False):
    """
    debug: print raymisses
    """
    Nc = 5 if keep_dirs else 2
    L = len(p0s)
    spot = np.zeros((L, Nc))
    for i in range(L):
        try:
            raypack = rb.trace_bare(
                    path_dlo, p0s[i], dirs[i], wvl_nm, wvl_idx, check_apertures=True
                )
            spot[i, :2] = raypack.ray[-1].p[:2]
            if keep_dirs:
                d_global = loc2glob[-1].apply_dir(raypack.ray[-1].d)
                spot[i, 2:5] = d_global
                
        except ValueError as ray_miss:
            if debug:
                print(ray_miss)
            spot[i, :] = np.nan
    return spot

def traces_from_list_planes(path_dlo, wvl_nm, wvl_idx, p0s, dirs, loc2glob, partial_spots:typing.List[PartialSpot], keep_dirs=False, debug=False):
    L = len(p0s)
    Nc = 5 if keep_dirs else 2
    spots = [np.zeros((L, Nc)) for _ in (partial_spots)]
    
    for i in range(L):
        try:
            raypack = rb.trace_bare(
                    path_dlo, p0s[i], dirs[i], wvl_nm, wvl_idx, check_apertures=True
                )
            for j, partial_spot in enumerate(partial_spots):
                if is_coordinate_present(raypack, partial_spot, loc2glob):
                    p, d = extrapolate_coordinate(raypack, partial_spot, loc2glob)
                    spots[j][i,:2] = p[:2]
                    if keep_dirs:
                        spots[j][i,2:5] = d
                else:
                    spots[j][i, :] = np.nan
        except ValueError as ray_miss:
            if debug:
                print(ray_miss)
            for j in range(len(spots)):
                spots[j][i, :] = np.nan
        
    return spots

# (0.893, (4.35644708304546, (6.419142528762417 || )8.591043047791507, (11.741935115527781, )14.112070300229895 ||
# (17.248814552141123, )19.2783038226035
def check_overlaps(interfaces, gaps):
    z = 0
    prev_edge = -np.inf
    for itf, g in zip(interfaces[1:-1], gaps[1:]):
        new_edge =  z + sag(itf.geometry.geometry_type, itf.geometry.cv, itf.geometry.ec, itf.geometry.a, itf.max_aperture, 0)
        if prev_edge > new_edge:
            return False
        prev_edge = new_edge
        z += g.t
    return True

def setup_path(gaps, len_wvls, interfaces, path_loc2next_coords_short, conjugate, orig_t_list, loc2glob_coords, pos):
    path_loc2next_coords = copy.deepcopy(path_loc2next_coords_short)
    lastloc2sensor = sensor_transform(
        conjugate, orig_t_list, pos, loc2glob_coords[-1]
    )
    last_gap = orig_t_list[-1] + pos
    path_loc2next_coords.append(lastloc2sensor)
    path_loc2next_coords.append(None) # last tr is dummy
    path = [
        (gap, interface, tr)
        for gap, interface, tr in zip(
            gaps + [Gap_wv(t=last_gap, n=np.ones(len_wvls)), None], interfaces, path_loc2next_coords
        )
    ] # adding gap to sensor + dummy last gap
    return path

def binary_search_max_true(f, low, high, eps=1e-6):
    mid = (high + low) / 2.0
    while high - low > eps:
        if f(mid):
            low = mid
        else:
            high = mid
        mid = (high + low) / 2.0
    return mid

def hit(path_dlo, p0, d0, wvl_nm, wvl_idx):
    try:
        rb.trace_bare(path_dlo, p0, d0, wvl_nm, wvl_idx, check_apertures=True)
        return True
    except Exception:
        return False

def coordinates_first_element(path_dlo, loc2glob):
    _, first_int, _ = path_dlo[1]
    max_ap = first_int.max_aperture
    up_loc = np.zeros((3,))
    down_loc = np.zeros((3,))
    up_loc[1] = max_ap/2
    down_loc[1] = -max_ap/2
    up_glob = loc2glob[0].apply_point(up_loc)
    down_glob = loc2glob[0].apply_point(down_loc)
    return up_glob, down_glob

def find_aperture(path_dlo, wvl_nm, wvl_idx):
    # start from 0.0, up every time
    p_0 = np.zeros((3,))
    d_x_rad = lambda x: [0.0, np.sin(x), np.cos(x)]
    f = lambda x: hit(path_dlo, p_0, d_x_rad(x), wvl_nm, wvl_idx)
    ap = binary_search_max_true(f, 0.0, 1.0)
    return ap


def find_fov_n(path_dlo, wvl_nm, wvl_idx, loc2glob):
    # flood the first element with rays and see if some pass
    # start from 0,0, go up in p till error
    N = 25
    s_up, s_down = coordinates_first_element(path_dlo, loc2glob)
    
    def f(height):
        origin = np.zeros((3,))
        origin[1] = height

        dir_up = s_up - origin
        dir_up /= np.linalg.norm(dir_up)

        dir_down = s_down - origin
        dir_down /= np.linalg.norm(dir_down)

        zero_to_one = np.linspace(0, 1, N).reshape(-1, 1)
        vectors = zero_to_one * dir_up.reshape(1, -1) + (1 - zero_to_one) * dir_down.reshape(1, -1)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        
        for d in vectors:
             if hit(path_dlo, origin, d, wvl_nm, wvl_idx):
                 return True
        return False
    
    hfov = binary_search_max_true(f, 0.0, 100.0)
    return hfov
    

class BareModel(object):
    def __init__(
        self,
        struct_w_sd,
        obj_distance,
        p_thetas: typing.List[common.PTheta],
        positions,
        wvls,
        wv_analysis,
        δangle,
        Nangle,
        mask,
        last_disp_zero=True,
        do_rotz=True,
        explicit_rays=None,
        keep_dirs=False, # output also dirs of vectors
        measure=False, # measure ENP, HFOV (approximately)
        other_positions:typing.List[typing.Tuple[int, float]]=[], # element after which to put a plane + distance from last interface of element
        safe=False
    ) -> None:
        if not safe:
            for pt in p_thetas:
                for wv in wvls:
                    check_feasibility(struct_w_sd, obj_distance, pt, wv, δangle)

        first_aperture = 100.0

        self.interfaces, self.gaps, _ = dlo_interfaces(struct_w_sd["seq"], struct_w_sd["c_list"], [], 
                                             struct_w_sd["n_list"], 
                                             struct_w_sd["v_list"], 
                                             struct_w_sd["t_list"], 
                                             struct_w_sd["ec_list"], 
                                             struct_w_sd["a_matrix"], 
                                             wvls, 
                                             [first_aperture] + struct_w_sd["sd_list"], 
                                             conjugate=obj_distance) # {N_interfaces + 2}, {N_interfaces+1}
        
        print(check_overlaps(self.interfaces, self.gaps))

        self.gaps = self.gaps[:-1] # we deal with gap to sensor seprately {N_interfaces}

        self.wvls = wvls
        self.p_thetas = p_thetas
        self.positions = positions
        self.δangle = δangle
        self.Nangle = Nangle
        self.n_interfaces = len(struct_w_sd["c_list"])
        self.elements_indices, self.ag_indices = seq_elements(struct_w_sd["seq"])
        self.orig_t_list = struct_w_sd["t_list"]
        self.do_mask = mask >= 0  # FIXME implement that
        self.mask = mask
        self.el2loc_coords, self.loc2el_coords = generate_local_transforms(
            struct_w_sd["t_list"], self.elements_indices
        )
        self.conjugate = obj_distance
        self.other_positions = []
        self.last_disp_zero = last_disp_zero
        self.do_rotz = do_rotz
        self.struct_w_sd = struct_w_sd
        
        self.keep_dirs= keep_dirs
        self.measure= measure
        
        self.other_planes = [self.element_pos_to_global(idx, z) for idx, z in other_positions]
        
        self.fromsel = False
        if explicit_rays is not None:
            self.fromsel = True
            self.p0s, self.dirs = explicit_rays
    
    def check_ray(self, p0, d):
        _, _, loc2glob_coords, _, path_loc2next_coords_short = generate_all_transforms(
            self.conjugate,
            self.orig_t_list,
            self.elements_indices,
            self.loc2el_coords,
            {},
            last_disp_zero=self.last_disp_zero,
            do_rotz=self.do_rotz
        )
        path = setup_path(self.gaps, len(self.wvls), self.interfaces, path_loc2next_coords_short,
                                  self.conjugate, self.orig_t_list, loc2glob_coords, 0.0)
        sp = trace_from_list(path, self.wvls[0], 0, [p0], [d], loc2glob_coords)
        return not np.any(np.isnan(sp))

    def element_pos_to_global(self, element_idx, pos_z):
        _, _, loc2glob_coords, _, path_loc2next_coords = generate_all_transforms(
            self.conjugate,
            self.orig_t_list,
            self.elements_indices,
            self.loc2el_coords,
            dict(),
            last_disp_zero=self.last_disp_zero,
            do_rotz=self.do_rotz
        )
        interface_idx = self.elements_indices[element_idx][-1] - 1 # in elements_indices interfaces comprise conjugate
        z_global = loc2glob_coords[interface_idx].apply_point(np.zeros(3))[2] + pos_z
        return PartialSpot(interface_idx, z_global)
        
    def get_spot_changed(self, inputs_sample):
        spots = []
        issues = []

        _, _, loc2glob_coords, _, path_loc2next_coords_short = generate_all_transforms(
            self.conjugate,
            self.orig_t_list,
            self.elements_indices,
            self.loc2el_coords,
            inputs_sample,
            last_disp_zero=self.last_disp_zero,
            do_rotz=self.do_rotz
        )
        """
        e.g.
        11 gaps: first + 9 gaps + last, 12 interfaces: 10 interfaces + first one + last one, 
        4 elements, 5 air gaps: 3 "real" + first + last -> 12 raysegs but 10 loc2glob_coords (only "internal" to global)
        """
        measures = np.zeros((len(self.wvls), 2))
        Nc = 5 if self.keep_dirs else 2
        try: # 
            for idx, wvl in enumerate(self.wvls):
                path = setup_path(self.gaps, len(self.wvls), self.interfaces, path_loc2next_coords_short,
                                  self.conjugate, self.orig_t_list, loc2glob_coords, self.positions[0])
                epd = find_aperture(path, wvl, idx)
                hfov = find_fov_n(path, wvl, idx, loc2glob_coords)
                measures[idx,0] = epd
                measures[idx,1] = hfov
            for pos in self.positions:
                path = setup_path(self.gaps, len(self.wvls), self.interfaces, path_loc2next_coords_short,
                                  self.conjugate, self.orig_t_list, loc2glob_coords, pos)


                if self.fromsel:
                    for idx, wvl in enumerate(self.wvls):
                        spot = trace_from_list(path, wvl, idx, self.p0s, self.dirs, loc2glob_coords, keep_dirs=self.keep_dirs)
                        spots.append(spot)
                else:
                    for p_theta in self.p_thetas:
                        for idx, wvl in enumerate(self.wvls):

                            spot = trace(path, wvl, idx, p_theta, self.δangle, self.Nangle, loc2glob_coords, keep_dirs=self.keep_dirs)
                            if self.do_mask:
                                _, _, spot = mask_spot(spot, self.Nangle, self.mask)
                            else:
                                spot = spot.reshape(-1, Nc)
                            if np.any(np.isnan(spot)):
                                raise ValueError("unmasked errors")
                        # masking
                            spots.append(spot)
            if len(self.other_planes) > 0:
                path = setup_path(self.gaps, len(self.wvls), self.interfaces, path_loc2next_coords_short,
                                  self.conjugate, self.orig_t_list, loc2glob_coords, 0.0)
                if self.fromsel:
                    for idx, wvl in enumerate(self.wvls):
                        spots_op = traces_from_list_planes(path, wvl, idx, self.p0s, self.dirs, loc2glob=loc2glob_coords, partial_spots=self.other_planes, keep_dirs=self.keep_dirs)
                        spots = spots + spots_op
                else:
                    print("ERROR: not available combination (other planes+grid)")
            len_positions = len(self.positions) + len(self.other_planes)
            if not self.fromsel:
                spots = common.reshape_list(
                    spots, len_positions, len(self.p_thetas), len(self.wvls)
                )
        except Exception as e:
            print(f"error for {inputs_sample}: {e}")
            return None
        ret = dict(spots=spots)
        if self.measure:
            ret["measures"] = measures
        return ret

    def displacements_dim(self):
        # last element is not changed
        return len(self.elements_indices) - 1 if self.last_disp_zero else len(self.elements_indices)

    def tilts_dim(self):
        return len(self.elements_indices)

    def dxdy_dim(self):
        return len(self.elements_indices)
    
    def pic(self, fname):
        p, _, _ = art.model_from_parameters_sizes_rt(**self.struct_w_sd, wl_nm=self.wvls[0], obj_distance=self.conjugate, verbose=True)
        p.display(filePath=fname, onlyPrincipalAndAxialRays=False, limitObjectToFieldOfView=False)

def acceptable_selection(struct_w_sd, obj_distance, wv, p_amp, theta_amp, Nmax, δangle, seed):
    dirs = []
    p0s = []
    rng = np.random.default_rng(seed=seed)
    i = 0
    path_rt, _, _ = art.model_from_parameters_sizes_rt(
            **struct_w_sd, wl_nm=wv, obj_distance=obj_distance, verbose=False
        )
    max_height = art.rt_max_height(path_rt)
    while i < Nmax:
        theta = rng.uniform(-theta_amp, theta_amp)
        phi_orig = rng.uniform(0.0, 2*np.pi)
        phi = rng.uniform(0.0, 2*np.pi)
        height = rng.uniform(0, max_height/2)
        p0 = np.array([height*np.cos(phi_orig), height*np.sin(phi_orig), 0.0])
        try:
            min_angle, max_angle = art.rt_max_dirs(path_rt, height)
            theta = rng.uniform(min_angle, max_angle)
            check_feasibility(struct_w_sd, obj_distance, common.PTheta(height, theta), wv, δangle)
        except Exception as e:
            continue
        else:
            i += 1
        p0s.append(p0)
        print(p0)
        polar_side = np.array([np.sin(theta)*np.sin(phi), np.sin(theta)*np.cos(phi), np.cos(theta)])
        dirs.append(polar_side)
    return p0s, dirs

def acceptable_selection_nonparax(struct_w_sd, obj_distance, wv, p_amp, theta_amp, Nmax, δangle, seed, angle_guard=0.0):
    dangle = 1.0/180.0*np.pi
    Nangle = 20
    struct_w_sd_copy = copy.deepcopy(struct_w_sd)
    struct_w_sd_copy["sd_list"] = [s/2 for s in struct_w_sd["sd_list"]]
    dummy_model = BareModel(struct_w_sd_copy, obj_distance, [], [0.0], [wv], wv, dangle, Nangle, 2, False, True, [[],[]])
    generator = np.random.default_rng(seed)
    path_rt, _, _ = art.model_from_parameters_sizes_rt(
            **struct_w_sd, wl_nm=wv, obj_distance=obj_distance, verbose=False
        )
    max_height = art.rt_max_height(path_rt)
    i = 0
    p0s = []
    dirs = []
    while i < Nmax:
        #theta = generator.uniform(-theta_amp, theta_amp)
        phi_orig = generator.uniform(0.0, 2*np.pi)
        phi = generator.uniform(0.0, 2*np.pi)
        height = generator.uniform(0, max_height/2)
        p0 = np.array([height*np.cos(phi_orig), height*np.sin(phi_orig), 0.0])
        min_angle, max_angle = art.rt_max_dirs(path_rt, height)
        amp_angle = (max_angle - min_angle)
        guard = 0.5*angle_guard*amp_angle
        theta = generator.uniform(min_angle + guard, max_angle - guard)
        polar_side = np.array([np.sin(theta)*np.sin(phi), np.sin(theta)*np.cos(phi), np.cos(theta)])
        if not dummy_model.check_ray(p0, polar_side):
            continue
        else:
            i += 1
        p0s.append(p0)
        print(p0)
        
        dirs.append(polar_side)
    return p0s, dirs

def max_height(struct_w_sd, obj_distance, wvl):
    path_rt, _, _ = art.model_from_parameters_sizes_rt(
        **struct_w_sd, wl_nm=wvl, obj_distance=obj_distance
    )
    return art.rt_max_height(path_rt)

def middle_angle(struct_w_sd, obj_distance, wvl, p):
    path_rt, _, _ = art.model_from_parameters_sizes_rt(
        **struct_w_sd, wl_nm=wvl, obj_distance=obj_distance
    )
    max_height = art.rt_max_height(path_rt)
    assert p <= max_height
    min_angle, max_angle = art.rt_max_dirs(path_rt, p)
    angle = (max_angle+min_angle)/2
    return angle

def angle_parallel_spot(struct_w_sd, obj_distance, wvl, p, Nmax, amp):
    theta = middle_angle(struct_w_sd, obj_distance, wvl, p)
    print(theta)
    dir = np.array([0.0, np.sin(theta), np.cos(theta)])
    
    x = np.linspace(-amp/2, amp/2, Nmax)
    y = np.linspace(-amp/2, amp/2, Nmax)
    
    p0s = list()
    dirs = list()
    for x_ in x:
        for y_ in y:
            if x_**2 + y_**2 <= (amp/2)**2:
                p0 = np.array([x_, y_+p, 0.0])
                p0s.append(p0)
                dirs.append(dir)
    return p0s, dirs

def make_panasonic(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    """
    from Panasonic Lumix G Vario 7-14 mm F 4.0 asph
    https://www.photonstophotos.net/GeneralTopics/Lenses/OpticalBench/OpticalBench.htm#Data/US20100194930_Example02P.txt
    """
    struct_w_sd = {
        "seq": "cgtctcgtctcgtctcgtcgtctcgtcgtctcgtcgtctcgtcgtctcgtctcgtctcgtctcgtcgtct",
        "c_list": [
            0.030797469679891103, 0.04992062620433511, 0.03496674662396061, 0.060350030175015085, 0.04872985629565378, 0.08737058232493121,
            -0.009925538609352635, 0.05107226214370713, 0.010765803931025646, 0.053023675070919166, 0.14829314589079692,
            0.008601898955213353, 0.001677991430833361, 0.07232331414354731, -0.04733391711831113, -0.10305135048794814, 0.04763991844045963,
            -0.06361808789475024, -0.01705114148866696,  -0.0484902558830803, 0.02411416610802182, -0.048022436082137576, 0.03752697251149263,
            0.057035630158159795,  0.0122219207481771,  0.03666939242483691,  -0.024765164329247906,
        ],
        "t_list": [            2.0,            6.2737,            1.8,            2.7009,            1.7,            8.0725,            1.0,            4.0041,            19.1344,
            0.7,
            2.2504+1.8956,            1.9956,            0.7,            2.3462,            1.3208,            0.8,            2.8726,
            0.2, 1.9785, 0.2, 3.238, 2.5108, 0.8, 5.1707, 0.9, 3.5813, 15.3868,
        ],
        "n_list": [ 1.8079637399815793, 1.8079637399815793, 1.812328944087067, 1.4981904663284755, 1.811451393368231, 1.7465614618839016, 1.6772898106162193, 1.8546220593933411,
            1.5184404375658098,
            1.5184404375658098, 1.4981904663284755, 1.4981904663284755, 1.4981904663284755, 1.5200389541893455, 1.8122237549373708, 1.5245051415250273,
        ],
        "v_list": [ 46.5, 46.5, 40.9, 81.6, 33.3, 49.2, 32.2, 23.8, 64.2, 64.2, 81.6, 81.6, 81.6, 59.0, 25.5, 70.1,
        ],
        "s_list": [],
        "ec_list": [
            1.0, 1.0, 1.0, 1.0, 1.0, 0.606493, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ],
        "a_matrix": [
            np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20), np.array(
                [  0.00000e00, 0.00000e00,  0.00000e00,  -2.91092e-05,  0.00000e00,  -9.83771e-08,  0.00000e00,  -1.09494e-09,  0.00000e00,  7.89710e-12,  0.00000e00,  -4.73408e-14,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,
                ]
            ),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  
            np.array(    [  0.00000e00,  0.00000e00,  0.00000e00,  5.27176e-05,  0.00000e00,  2.51049e-07,  0.00000e00,  -5.97520e-09,  0.00000e00,  8.53715e-11,  0.00000e00,  -4.07934e-13,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,      ]
            ),
        ],
        "sd_list": [
            24.485,  18.005,  18.555,  14.045,  15.135,  11.715,  12.78,  10.67,  10.14,  3.82,  3.82,  3.82,
            4.53,  4.53,  4.86,  4.33,  5.705,  6.245,  6.335,  7.04,  7.515,  7.515,  9.055,  8.0,  9.915,  9.915,  10.27,
        ],    
    }
    obj_distance =50.0
    wvls = [450.0,550.0]
    positions = [0.0,10.0]
    dangle = 1.0 / 180.0 * np.pi
    Nangle = 20
    N_random_angles = 400
    np.random.seed(seed_samples) # probably useless
    generator_inputs = np.random.default_rng(seed_samples)
    #rays = acceptable_selection_nonparax(struct_w_sd, obj_distance, 550.0, None, None, N_random_angles, None, seed_rays)
    rays = acceptable_selection(struct_w_sd, obj_distance, 550.0, 5.0, 0.3, N_random_angles, 0.1, seed_rays)
    model = BareModel(
        struct_w_sd,
        obj_distance,
        [],
        positions,
        wvls,
        550.0,
        dangle,
        Nangle,
        2,
        False,
        False,
        explicit_rays=rays,
    )
    elements = 11
    limits = [(-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5), 
              (-0.1, 0.1), (-0.1, 0.1), (-0.1, 0.1), (-0.5, 0.5), (-0.5, 0.5)] # mm → - ←
    #example with no fault
    #limits = [(0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0), (0.0,0.0)] 
    translations = generator_inputs.uniform(-0.5, 0.5, (N, elements, 3)) # 2 mm ↑-↓ ↗︎-↙︎
    for i in range(elements):
        translations[:, i, -1] = generator_inputs.uniform(limits[i][0], limits[i][1], (N,))
    δ_max_angle = 0.5 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    # make first element 0-spot
    translations[0, :, :] = 0.0
    tilts[0, :, :] = 0.0
    inputs = dict(
        displacements=translations[:, :, 2], tilts=tilts, dxdy=translations[:, :, :2]
    )
    with open(save_dir + "_rays.pkl", "wb") as f:
        pickle.dump(rays, f)
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)

def make_panasonic_cones(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    """
    from Panasonic Lumix G Vario 7-14 mm F 4.0 asph
    https://www.photonstophotos.net/GeneralTopics/Lenses/OpticalBench/OpticalBench.htm#Data/US20100194930_Example02P.txt
    """
    struct_w_sd = {
        "seq": "cgtctcgtctcgtctcgtcgtctcgtcgtctcgtcgtctcgtcgtctcgtctcgtctcgtctcgtcgtct",
        "c_list": [
            0.030797469679891103, 0.04992062620433511, 0.03496674662396061, 0.060350030175015085, 0.04872985629565378, 0.08737058232493121,
            -0.009925538609352635, 0.05107226214370713, 0.010765803931025646, 0.053023675070919166, 0.14829314589079692,
            0.008601898955213353, 0.001677991430833361, 0.07232331414354731, -0.04733391711831113, -0.10305135048794814, 0.04763991844045963,
            -0.06361808789475024, -0.01705114148866696,  -0.0484902558830803, 0.02411416610802182, -0.048022436082137576, 0.03752697251149263,
            0.057035630158159795,  0.0122219207481771,  0.03666939242483691,  -0.024765164329247906,
        ],
        "t_list": [            2.0,            6.2737,            1.8,            2.7009,            1.7,            8.0725,            1.0,            4.0041,            19.1344,
            0.7,
            2.2504+1.8956,            1.9956,            0.7,            2.3462,            1.3208,            0.8,            2.8726,
            0.2, 1.9785, 0.2, 3.238, 2.5108, 0.8, 5.1707, 0.9, 3.5813, 15.3868,
        ],
        "n_list": [ 1.8079637399815793, 1.8079637399815793, 1.812328944087067, 1.4981904663284755, 1.811451393368231, 1.7465614618839016, 1.6772898106162193, 1.8546220593933411,
            1.5184404375658098,
            1.5184404375658098, 1.4981904663284755, 1.4981904663284755, 1.4981904663284755, 1.5200389541893455, 1.8122237549373708, 1.5245051415250273,
        ],
        "v_list": [ 46.5, 46.5, 40.9, 81.6, 33.3, 49.2, 32.2, 23.8, 64.2, 64.2, 81.6, 81.6, 81.6, 59.0, 25.5, 70.1,
        ],
        "s_list": [],
        "ec_list": [
            1.0, 1.0, 1.0, 1.0, 1.0, 0.606493, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ],
        "a_matrix": [
            np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20), np.zeros(20), np.array(
                [  0.00000e00, 0.00000e00,  0.00000e00,  -2.91092e-05,  0.00000e00,  -9.83771e-08,  0.00000e00,  -1.09494e-09,  0.00000e00,  7.89710e-12,  0.00000e00,  -4.73408e-14,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,
                ]
            ),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),  np.zeros(20),
            np.zeros(20),  np.zeros(20),  np.zeros(20),  
            np.array(    [  0.00000e00,  0.00000e00,  0.00000e00,  5.27176e-05,  0.00000e00,  2.51049e-07,  0.00000e00,  -5.97520e-09,  0.00000e00,  8.53715e-11,  0.00000e00,  -4.07934e-13,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,  0.00000e00,      ]
            ),
        ],
        "sd_list": [
            24.485,  18.005,  18.555,  14.045,  15.135,  11.715,  12.78,  10.67,  10.14,  3.82,  3.82,  3.82,
            4.53,  4.53,  4.86,  4.33,  5.705,  6.245,  6.335,  7.04,  7.515,  7.515,  9.055,  8.0,  9.915,  9.915,  10.27,
        ],    
    }
    p_thetas = [common.PTheta(0.0, 0.0), 
                common.PTheta(-0.01, 0.15)]
    obj_distance = 10.0
    wvls = [450.0, 550.0]
    positions = [10.0, 30.0]
    dangle = 0.01 / 180.0 * np.pi
    Nangle = 20
    N_random_angles = 100
    np.random.seed(seed_samples) # probably useless
    generator_inputs = np.random.default_rng(seed_samples)
    model = BareModel(
        struct_w_sd,
        obj_distance,
        p_thetas,
        positions,
        wvls,
        550.0,
        dangle,
        Nangle,
        2,
        False,
        False,
    )
    elements = 11
    limits = [(-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), 
              (-0.1, 0.1), (-0.1, 0.1), (-0.1, 0.1), (-2.0, 2.0), (-2.0, 2.0)] # mm → - ←
    translations = generator_inputs.uniform(-1.0, 1.0, (N, elements, 3)) # 2 mm ↑-↓ ↗︎-↙︎
    for i in range(elements):
        translations[:, i, -1] = generator_inputs.uniform(limits[i][0], limits[i][1], (N,))
    δ_max_angle = 1.0 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    # make first element 0-spot
    translations[0, :, :] = 0.0
    tilts[0, :, :] = 0.0
    inputs = dict(
        displacements=translations[:, :, 2], tilts=tilts, dxdy=translations[:, :, :2]
    )
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)


def make_patent_random(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    """
    from US patent
    ./database/photographic_primes/US02194413-1.zmx
    """
    # (1,2),(3),(4,5),(6),(7,8),(9,10)
    struct_6l = {'seq': 'cgtctcgtcgtctcgtcgtctcgtct', 
        'c_list': [0.04368110236209552, 0.0015708661418328187, 0.09687401572040302, 0.0576299212819263, 0.1481732284975934, -0.12920866134813158, 0.08748818898512677, -0.09623622052952828, 0.022547244099137432, -0.03933070866145666], 
        't_list': [2.06248, 0.1651, 3.84048, 1.11252, 2.5908+2.286, 1.11252, 4.05638, 0.0508, 2.5781, 16.89203617663], 
        'n_list': [1.6262227193773353, 1.6262227193773353, 1.6201630049114755, 1.6540584709211594, 1.6473149188640157, 1.6473149188640157], 
        'v_list': 6*[0.0], 
        's_list': [], 
        'ec_list': 11*[1.0],
        'a_matrix': 11*[np.zeros(20)],
        'sd_list': [7.471927166657758, 7.189318343694993, 5.994039322820596, 4.416696520621544, 3.465612667116124, 3.1001871793766274, 4.281934777472937, 5.139371556807073, 5.847610759729946, 6.093250861471177]
        }

    obj_distance = 30.0
    wvls = [450,550.0]
    positions = [0.0, 10.0]
    dangle = 1.0 / 180.0 * np.pi
    Nangle = 20
    N_random_angles = 400
    np.random.seed(seed_samples) # probably useless
    generator_inputs = np.random.default_rng(seed_samples)
    rays = acceptable_selection_nonparax(struct_6l, obj_distance, 550.0, None, None, N_random_angles, None, seed_rays, angle_guard=0.2)
    model = BareModel(
        struct_6l,
        obj_distance,
        [],
        positions,
        wvls,
        550.0,
        dangle,
        Nangle,
        2,
        False,
        False,
        explicit_rays=rays,
    )
    elements = 4
    limits = [(-1.0, 0.05), (-0.05, 1.0), (-1.0, 0.02), (-0.02, 1.0)] # mm → - ←
    translations = generator_inputs.uniform(-1.0, 1.0, (N, elements, 3)) # 2 mm ↑-↓ ↗︎-↙︎
    for i in range(elements):
        translations[:, i, -1] = generator_inputs.uniform(limits[i][0], limits[i][1], (N,))
    δ_max_angle = 1.0 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    inputs = dict(
        displacements=translations[:, :, 2], tilts=tilts, dxdy=translations[:, :, :2]
    )
    with open(save_dir + "_rays.pkl", "wb") as f:
        pickle.dump(rays, f)
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)


def make_patent_cones(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    """
    from US patent
    """
    struct_6l = {'seq': 'cgtctcgtcgtctcgtcgtctcgtct', 
        'c_list': [0.04368110236209552, 0.0015708661418328187, 0.09687401572040302, 0.0576299212819263, 0.1481732284975934, -0.12920866134813158, 0.08748818898512677, -0.09623622052952828, 0.022547244099137432, -0.03933070866145666], 
        't_list': [2.06248, 0.1651, 3.84048, 1.11252, 2.5908+2.286, 1.11252, 4.05638, 0.0508, 2.5781, 16.89203617663], 
        'n_list': [1.6262227193773353, 1.6262227193773353, 1.6201630049114755, 1.6540584709211594, 1.6473149188640157, 1.6473149188640157], 
        'v_list': 6*[0.0], 
        's_list': [], 
        'ec_list': 11*[1.0],
        'a_matrix': 11*[np.zeros(20)],
        'sd_list': [7.471927166657758, 7.189318343694993, 5.994039322820596, 4.416696520621544, 3.465612667116124, 3.1001871793766274, 4.281934777472937, 5.139371556807073, 5.847610759729946, 6.093250861471177]
        }
    
    p_thetas = [common.PTheta(0.0, 0.0), 
                common.PTheta(-3.25, 0.15)]
    generator_inputs = np.random.default_rng(seed_samples)

    """
    In [23]: path = mp([10.0, 9.0, 15.0, 14.08],
        ...:        [17.0,-19.0,-7.5, 8.0,10.0,-10.5],
        ...:        [1.9,2.0, 3.5]).saveFigure("delme.png", onlyPrincipalAndAxialRays=False)
    """
    obj_distance = 30
    wvls = [450.0, 580.0]
    positions = [ 10.0,30.0]
    dangle = 1.0 / 180.0 * np.pi
    Nangle = 20
    model = BareModel(struct_6l, obj_distance, p_thetas, positions, 
                      wvls, 550.0, dangle, Nangle, 2, False, False, 
                      safe=False)

    elements = 4
    limits = [(-1.0, 0.05), (-0.05, 1.0), (-1.0, 0.02), (-0.02, 1.0)] # mm → - ←
    translations = generator_inputs.uniform(-1.0, 1.0, (N, elements, 3)) # 2 mm ↑-↓ ↗︎-↙︎
    for i in range(elements):
        translations[:, i, -1] = generator_inputs.uniform(limits[i][0], 
                                                          limits[i][1], (N,))
    δ_max_angle = 1.0 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    inputs = dict(
        displacements=translations[:, :, 2], tilts=tilts, dxdy=translations[:, :, :2]
    )
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)

def make_real_lens_1(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    # from "./database/photographic_primes/US02194413-1.zmx"
    ref_wvl = 550.0
    struct_w_sd = {'seq': 'cgtctcgtcgtctcgtcgtctcgtct',
            'c_list': [0.04368110236209552,  0.0015708661418328187,  0.09687401572040302,  0.0576299212819263,
            0.1481732284975934,  -0.12920866134813158,  0.08748818898512677,  -0.09623622052952828,
            0.022547244099137432,  -0.03933070866145666],
 't_list': [2.06248,  
            0.1651,  
            3.84048,  
            1.11252,  
            2.5908 + 2.286,  
            1.11252,  
            4.05638,  
            0.0508,
  2.5781,  16.89203617663],
 'n_list': [1.6262227193773353,  1.6262227193773353,  1.6201630049114755,  1.6540584709211594,
  1.6473149188640157,  1.6473149188640157],
 'v_list': [15.0, 17.0, 14.0, 19.0, 15.0, 14.0],
 'sd_list': [7.471927166657758, 7.189318343694993, 5.994039322820596, 4.416696520621544, 3.465612667116124, 3.1001871793766274, 4.281934777472937, 5.139371556807073, 5.847610759729946, 6.093250861471177],
 'ec_list': 10*[1.0],
 'a_matrix': 10*[np.zeros(20)],
 's_list': []}

    obj_distance = 30.0
    # conj is ~50 from last surf
    wvls = [450.0, 580.0]
    positions = [0.0, 10.0]
    dangle = 1.0/180.0*np.pi
    Nangle = 20
    N_random_angles = 400
    #np.random.seed(43)
    generator_inputs = np.random.default_rng(seed_samples)
    rays = acceptable_selection(struct_w_sd, obj_distance, 550.0, 5.0, 0.5, N_random_angles, 0.1, seed_rays)
    model = BareModel(struct_w_sd, obj_distance, [], positions, wvls, 550.0, dangle, Nangle, 2, False, False,
                      explicit_rays=rays)
    elements = 4
    limits = [(-1.0, 0.05), (-0.05, 1.0), (-1.0,0.02), (-0.02, 1.0)]
    # Change range from [-1,1] to [-2,2]
    #translations = 2*np.random.rand(N, elements, 3) - 1.0
    translations = generator_inputs.uniform(-1.0, 1.0, (N, elements, 3))
    for i in range(elements):
        span = limits[i][1] - limits[i][0]
        mean = (limits[i][1] + limits[i][0])/2
        translations[:, i, -1] = mean + (np.random.rand(N) - 0.5)*span
    # Change range from [-1,1] to [-2,2]
    #tilts = 2*np.random.rand(N, elements, 2) - 1.0
    δ_max_angle = 1.0 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    inputs = dict(displacements=translations[:,:,2], tilts=tilts, dxdy=translations[:,:,:2])
    #example with no fault make all inputs 0
    inputs = {k: np.zeros_like(v) for k, v in inputs.items()}
    with open(save_dir + "_rays.pkl", "wb") as f:
        pickle.dump(rays, f)
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)
    

def make_patent_cones_original(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
    """
    from US patent
    """
    struct_6l = {'seq': 'cgtctcgtcgtctcgtcgtctcgtct',
            'c_list': [0.04368110236209552,  0.0015708661418328187,  0.09687401572040302,  0.0576299212819263,
            0.1481732284975934,  -0.12920866134813158,  0.08748818898512677,  -0.09623622052952828,
            0.022547244099137432,  -0.03933070866145666],
 't_list': [2.06248,  
            0.1651,  
            3.84048,  
            1.11252,  
            2.5908 + 2.286,  
            1.11252,  
            4.05638,  
            0.0508,
  2.5781,  16.89203617663],
 'n_list': [1.6262227193773353,  1.6262227193773353,  1.6201630049114755,  1.6540584709211594,
  1.6473149188640157,  1.6473149188640157],
 'v_list': [15.0, 17.0, 14.0, 19.0, 15.0, 14.0],
 'sd_list': [7.471927166657758, 7.189318343694993, 5.994039322820596, 4.416696520621544, 3.465612667116124, 3.1001871793766274, 4.281934777472937, 5.139371556807073, 5.847610759729946, 6.093250861471177],
 'ec_list': 10*[1.0],
 'a_matrix': 10*[np.zeros(20)],
 's_list': []}

    
    p_thetas = [common.PTheta(0.0, 0.0), common.PTheta(-3.25, 0.15)]
    generator_inputs = np.random.default_rng(seed_samples)

    """
    In [23]: path = mp([10.0, 9.0, 15.0, 14.08],
        ...:        [17.0,-19.0,-7.5, 8.0,10.0,-10.5],
        ...:        [1.9,2.0, 3.5]).saveFigure("delme.png", onlyPrincipalAndAxialRays=False)
    """
    obj_distance = 30
    wvls = [450.0, 580.0]
    positions = [10.0, 30.0]
    dangle = 1.0 / 180.0 * np.pi
    Nangle = 10
    model = BareModel(struct_6l, obj_distance, p_thetas, positions, 
                      wvls, 550.0, dangle, Nangle, 2, False, False, 
                      safe=False)

    elements = 4
    limits = [(-1.0, 0.05), (-0.05, 1.0), (-1.0, 0.02), (-0.02, 1.0)] # mm → - ←
    translations = generator_inputs.uniform(-1.0, 1.0, (N, elements, 3)) # 2 mm ↑-↓ ↗︎-↙︎
    for i in range(elements):
        translations[:, i, -1] = generator_inputs.uniform(limits[i][0], 
                                                          limits[i][1], (N,))
    δ_max_angle = 1.0 # deg
    tilts = generator_inputs.uniform(-δ_max_angle, δ_max_angle, (N, elements, 2))
    inputs = dict(
        displacements=translations[:, :, 2], tilts=tilts, dxdy=translations[:, :, :2]
    )
    common.gen_dataset_w_input(N, inputs, model, False, save_dir, start_from=start_from)


# def make_real_lens_1_cones(save_dir, N, start_from, seed_samples=42, seed_rays=43, **kw):
#     # from "./database/photographic_primes/US02194413-1.zmx"
#     ref_wvl = 550.0
#     struct_w_sd = {'seq': 'cgtctcgtcgtctcgtcgtctcgtct',
#             'c_list': [0.04368110236209552,  0.0015708661418328187,  0.09687401572040302,  0.0576299212819263,
#             0.1481732284975934,  -0.12920866134813158,  0.08748818898512677,  -0.09623622052952828,
#             0.022547244099137432,  -0.03933070866145666],
#  't_list': [2.06248,  
#             0.1651,  
#             3.84048,  
#             1.11252,  
#             2.5908 + 2.286,  
#             1.11252,  
#             4.05638,  
#             0.0508,
#   2.5781,  16.89203617663],
#  'n_list': [1.6262227193773353,  1.6262227193773353,  1.6201630049114755,  1.6540584709211594,
#   1.6473149188640157,  1.6473149188640157],
#  'v_list': [15.0, 17.0, 14.0, 19.0, 15.0, 14.0],
#  'sd_list': 10*[4.2],
#  'ec_list': 10*[1.0],
#  'a_matrix': 10*[np.zeros(20)],
#  's_list': []}
#     p_thetas = [common.PTheta(0.0, 0.0), 
#                 common.PTheta(-3.25, 0.15)]
#     generator_inputs = np.random.default_rng(seed_samples)
#     obj_distance = 10.0
#     # conj is ~50 from last surf
#     wvls = [450.0, 580.0]
#     positions = [0.0, 10.0]
#     dangle = 1.0/180.0*np.pi
#     Nangle = 20
#     np.random.seed(43)
#     model = BareModel(struct_w_sd, obj_distance, p_thetas, positions, wvls, 550.0, dangle, Nangle, 2, False, False,)
#     elements = 4
#     limits = [(-1.0, 0.05), (-0.05, 1.0), (-1.0,0.02), (-0.02, 1.0)]
#     translations = 2*np.random.rand(N, elements, 3) - 1.0
#     for i in range(elements):
#         span = limits[i][1] - limits[i][0]
#         mean = (limits[i][1] + limits[i][0])/2
#         translations[:, i, -1] = mean + (np.random.rand(N) - 0.5)*span
#     tilts = 2*np.random.rand(N, elements, 2) - 1.0
#     inputs = dict(displacements=translations[:,:,2], tilts=tilts, dxdy=translations[:,:,:2])
#     common.gen_dataset_w_input(N, inputs, model, True, save_dir, start_from=start_from)


"""
1 new type of spot: straight rays
2 boilerplate for hyper
3 kNN + genetic
4 3D
5 parallel
6 differentiable

"""

"""
parameters:
c_list, t_list, seq, n_list, v_list, ec_list, a_matrix, sd_list, s_list?, 
obj_distance, wvls, positions
p_thetas, Nangle, dangle
mask
"""

if __name__ == "__main__":
    # do single lens
    #make_one_lens_dataset("one_lens", 100000, start_from=37652)
    parser = argparse.ArgumentParser()
    parser.add_argument("--function")
    parser.add_argument("--name")
    parser.add_argument("--N", type=int, default=500000)
    parser.add_argument("--seed_samples", type=int, default=42)

    functions = {
        "patent_cones": make_patent_cones,
        "patent_random": make_patent_random,
        "panasonic": make_panasonic,
        "panasonic_cones": make_panasonic_cones,
        "patent_original": make_real_lens_1,
        "patent_cones_original": make_patent_cones_original,
    }
    args = parser.parse_args()
    
    fn = args.function
    name = args.function if args.name is None else args.name
    f = functions[fn]
    print(f"writing dataset in {name}")
    f(name, args.N, start_from=0, seed_samples=args.seed_samples)

"""
1 kNN vs theta
2 image
3 deepxi + gan
4 clean + gan?
5 meir


TODO
10M 6l
3l - from 6l
2l - nonrandom
images

"""