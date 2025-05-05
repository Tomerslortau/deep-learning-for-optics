"""
### ZeMax file (.zmx)

look at the following:

ENPD - entrance pupil diameter
SURF (CURV, DISZ, DIAM, GLAS) - surfaces
YFLN - fields of view

### `diffoptics`

### `rayoptics` - can read Zemax easily but doesn't support "float by spot size"

OpticalModel:

contains the following:

sm  = opm['seq_model']
osp = opm['optical_spec']
pm = opm['parax_model']
em = opm['ele_model']
pt = opm['part_tree']
ar = opm['analysis_results']

surface types:
Spherical - linear
EvenPolynomial (curvature, conic constant/asphere, <= 10 even polynomial coefficients (till 20th order)) - order is coefs[0] is r^2 , coefs[1] is r^4 etc... [see rayoptics/elem/profiles.py]
RadialPolynomial (curvature, conic constant / asphere (1+cc), <= 10 polynomial coeffs) - order is coefs[0] is r, coefs[1] is r^2 etc... [see rayoptics/elem/profiles.py#L932]
NB: usually used coefs start from r^4 so coefs[1] in Even, coefs[3] in Radial
Conic (curvature, conic constant / asphere (1+cc))

type of fov:
osp.field_of_view.key
fov:
osp.field_of_view.fields

wavelengths:
opm.optical_spec.spectral_region.wavelengths
opm.optical_spec.spectral_region.central_wvl

aperture?
opm.optical_spec.pupil.key

conjugate:
opm.specsheet.conjugate_type

contains N interfaces (0th is obj, N-1th is image) and N-1 gaps
interfaces can have a Decenter

each gap has an associated medium

### Others

- `rayopt` - says it can read zmx but it really can't
- `raytracing` - says it can read zmx but it can't - but it can be modified to provide data


### Our representation
- "c_list, s_list, n_list, v_list, t_list, epd" should suffice to represent a system uniquely, although some maximum FOV could be needed too

- "ec_list" could be sufficient to represent simple aspherics. Represents the (1+k) in asph. formula
- "a_matrix" could be sufficient to represent aspheric surfaces, if added to the previous ones. Represents + r, r^2, r^3 ... coefs in sag(r) asph.formula (usually they start to matter from r^4 - a_matrix[surf_i][3])

"""
import os
import sys
sys.path.append("DiffOptics")
from rayoptics.environment import open_model, OpticalModel, InteractiveLayout, PupilSpec, WvlSpec
from rayoptics.parax.specsheet import create_specsheet_from_model
from rayoptics.elem import profiles
from typing import cast, Tuple, List, Optional, Any, Dict, Sequence
import csv
from Diffoptics import diffoptics as do
import torch
from Diffoptics.diffoptics import basics
from Diffoptics.diffoptics import optics
import shutil as sh
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass
from enum import Enum, auto
import numpy as np
import re
import raytracing
import io
import base64
import dataset_generation.rayoptics_utils as ro_utils

MAX_ASPH_COEFF = 20 # r^21

class IssueType(Enum):
    Parse = auto()
    Crash = auto()
    ExamineCrash = auto()
    NegativeThickness = auto()
    SpotRaytracingCrash = auto()
    AsphericSurfaces = auto()
    FieldZero = auto()
    FieldNotAngle = auto()
    ConjugateFinite = auto()
    HighFieldOfView = auto()
    BigSpot = auto()
    NanSpot = auto()
    SetupCrash = auto()

@dataclass
class Issue(object):
    issue_type: IssueType
    payload: Any

@dataclass
class LensSystem(object):
    path: str
    z_file: str
    opm: Optional[OpticalModel]
    issues: List[Issue]
    data: Dict[str, Any]
    flag: bool # placeholder, can be useful


def surface_type_from_coeffs(ec, al):
    if ec == 1.0 and np.all(al == 0.0):
        return "s" # spherical
    elif ec != 1.0 and np.all(al == 0.0):
        return "c" # conic
    elif np.all(al[0::2] == 0.0):
        return "e" # even polynomial
    else:
        return "r" # radial polynomial

def calculate_pars(opm, wv_nm):
    osp = opm['optical_spec']
    osp['wvls'].set_from_list([[wv_nm,1]])
    osp['wvls'].reference_wvl = 0
    opm.update_model()
    ar = opm['analysis_results']
    efl = ar['parax_data'].fod.efl
    epd = 2*ar['parax_data'].fod.enp_radius

    return efl, epd

def calculate_pars_cote(path):
    pass

def calculate_pars_diffoptics(path):
    efl = path.effectiveFocalLengths()
    return efl

def calculate_spot_diagram(opm, wv_nm, num_rays=22, last_dist=0.0, fov=0.0, mask=2, center="ray"):
    issues = []
    out = dict(spot=None)
    try:
        ro_utils.setup_opm_wlↆ(opm, wv_nm)
        ro_utils.setup_opm_fovsↆ(opm, [0.0, fov, fov + 1.5]) # we need only the middle one, first is for safety, third for having less rays falling out of picture
    except Exception as e:
        issues.append(Issue(IssueType.SetupCrash, None))
    try:
        X, Y, spot = ro_utils.spot_masked(opm, num_rays, 1, mask_width=mask, center=center) # 1: middle fov
        if np.any([s.std() > 1e-2 for s in spot]): # for each wvl
            issues.append(Issue(IssueType.BigSpot, spot.std()))
        if np.any(np.isnan(spot)):
            issues.append(Issue(IssueType.NanSpot, None))
        spot_wl = spot[0]
        out = dict(spot=spot_wl, X=X, Y=Y)
    except Exception as e:
        issues.append(Issue(IssueType.SpotRaytracingCrash, None))
    return out, issues



def differentiable_model(opm, wv_n_nm, device=torch.device('cpu')):
    class Mat():
        def __init__(self, n, is_air) -> None:
            self.n = n
            self._is_air = is_air
        def ior(self, wl):
            return self.n
        def is_air(self):
            return self._is_air
    
    sm  = opm['seq_model']
    lens = do.Lensgroup(device=device)
    N_interfaces = len(sm.ifcs)
    N_gaps = len(sm.gaps)
    surfaces = []
    gaps = []
    d_cumulative = 0.0
    gaps.append(Mat(1.0, True))
    for i in range(1, N_interfaces-1):
        previous_thickness = sm.gaps[i-1].thi
        curvature = 0.0 if sm.ifcs[i].profile.r == 0 else 1/sm.ifcs[i].profile.r
        semidiamater = sm.ifcs[i].max_aperture
        surfaces.append(optics.Aspheric(semidiamater, previous_thickness, curvature))
        n, _ = ro_utils.get_n_v(sm.gaps[i].medium, wv_n_nm)
        is_air_gap = ro_utils.is_air(sm.gaps[i].medium)
        gaps.append(Mat(n, is_air_gap))
        d_cumulative += previous_thickness
    d_cumulative += sm.gaps[N_gaps-1].thi
    lens.load(surfaces, gaps)
    lens.d_sensor = d_cumulative
    """ example
    lens = do.Lensgroup(device=torch.device('cpu'))
    R1 = 100.0
    R2 = -100.0
    d = 3.0
    n = 1.4
    f = 1.0/((n-1)*(1/R1 - 1/R2 + (n-1)*d/(n*R1*R2) )) #  lensmaker's equation
    lens.load([optics.Aspheric(5, 0, 1/R1), optics.Aspheric(5, d, 1/R2)], 
            [Mat(1.0, True), Mat(n, False), Mat(1.0, True)])
    """
    ray_init = lens.sample_ray(550, M=21) # 2d grid
    #lens.d_sensor = d + f
    ps = lens.trace_to_sensor(ray_init) # tensor {N = M^2; 3: XY?, XY?, Z (constant)}
    return lens


def extract_structure(opm, wv_n_nm, add_sd=False):
    """ Get structural parameters - in the format we will write to the csv
    """
    sm  = opm.seq_model

    # surfaces have the aperture stop
    stop_surface_idx = sm.stop_surface

    # coordinates are in sm.gbl_tfrms[idx][1][2]
    # idx 1 is first object
    # idx len-2 is last one
    
    # assumption: set of elements (lenses + air gaps)
    N_interfaces = len(sm.ifcs)
    N_gaps = len(sm.gaps)
    assert len(sm.gbl_tfrms) == N_interfaces, "len(sm.gbl_tfrms) != N_interfaces"
    assert N_gaps + 1 == N_interfaces, "N_gaps + 1 != N_interfaces"
    assert abs(sm.gbl_tfrms[1][1][2]) < 1e-8, "object should be here"

    assert stop_surface_idx is None or 1 <= stop_surface_idx <= N_interfaces - 2, "stop surface should be in the middle"
    
    sequence = []
    c_list = []
    n_list = []
    v_list = []
    t_list = []
    s_list = []
    ec_list = []
    sd_list = []
    a_matrix = []
    
    for i in range(1, N_interfaces-1):
        # curvature
        sequence.append("c")
        
        radius_of_curvature = sm.ifcs[i].profile.r
        c = 1/radius_of_curvature if radius_of_curvature != 0.0 else 0.0
        ec = 1.0
        al = np.zeros(MAX_ASPH_COEFF)
        if ro_utils.surface_type(sm.ifcs[i]) in ('Conic', 'EvenPolynomial', 'RadialPolynomial'):
            ec = sm.ifcs[i].profile.ec
            # length limit if sm.ifcs[i].profile.coefs is longer than 20 (radial) or 10 (even)
            if ro_utils.surface_type(sm.ifcs[i]) == "RadialPolynomial":
                al[:len(sm.ifcs[i].profile.coefs)] = np.array(sm.ifcs[i].profile.coefs)[:MAX_ASPH_COEFF]
            elif ro_utils.surface_type(sm.ifcs[i]) == "EvenPolynomial":
                al[1::2][:len(sm.ifcs[i].profile.coefs)] = np.array(sm.ifcs[i].profile.coefs)[:MAX_ASPH_COEFF//2]
        sd = sm.ifcs[i].max_aperture
        c_list.append(c)
        ec_list.append(ec)
        a_matrix.append(al)
        sd_list.append(sd)

        # glass - optional
        if not ro_utils.is_air(sm.gaps[i].medium):
            sequence.append("g")
            n, v = ro_utils.get_n_v(sm.gaps[i].medium, wv_n_nm)
            n_list.append(n)
            v_list.append(v)

        # thickness
        sequence.append("t")
        t_list.append(sm.gaps[i].thi)
        
        # stop - optional
        if stop_surface_idx is not None and i == stop_surface_idx:
            sequence.append("s")
            s_list.append(sm.ifcs[i].max_aperture) # sd
    
    sequence_s = "".join(sequence)
    first_gap = sm.gaps[0].thi
    info = dict(first_gap=first_gap)
    output = dict(seq=sequence_s, 
                c_list=c_list, 
                t_list=t_list,
                n_list=n_list, 
                v_list=v_list, 
                s_list=s_list,
                ec_list=ec_list,
                a_matrix=a_matrix)
    if add_sd:
        output['sd_list'] = sd_list
    return output, info


def layout_fig(opm):
    layout_plt = plt.figure(FigureClass=InteractiveLayout, opt_model=opm).plot() # type: ignore
    bio = io.BytesIO()
    layout_plt.savefig(bio, format="png")
    bio.seek(0)
    s = bio.read()
    bio.close()
    return base64.b64encode(s)

def layout_fig_cote(imaging_path):
    bio = io.BytesIO()
    imaging_path.display(filePath=bio) # png by default
    bio.seek(0)
    s = bio.read()
    bio.close()
    return base64.b64encode(s)

def save_system_figure(opm, name, folder="database/images"):
    name_end = os.path.basename(name)
    name_bare, _ = os.path.splitext(name_end)
    layout_plt = plt.figure(FigureClass=InteractiveLayout, opt_model=opm).plot() # type: ignore
    layout_plt.savefig(os.path.join(folder, name_bare + '.png'))

def save_spot_figure(opm, fov, name, folder):
    name_end = os.path.basename(name)
    name_bare, _ = os.path.splitext(name_end)
    out, _ = calculate_spot_diagram(opm, 550.0, fov=fov)
    if out['spot'] is None:
        return None
    plt.figure()
    plt.scatter(out['spot'][:,0], out['spot'][:,1])
    plt.savefig(os.path.join(folder, name_bare + '.png'))


def extract_spec(opm):
    """ 
    - Fields of view
    - Conjugate
    - Aperture
    """
    osp = opm['optical_spec']
    max_field, _ = osp.field_of_view.max_field()
    issues = []
    if max_field == 0.0:
        issues.append(Issue(IssueType.FieldZero, None))
    if osp.field_of_view.key != ('field', 'object', 'angle'):
        issues.append(Issue(IssueType.FieldNotAngle, osp.field_of_view.key))
    if osp.field_of_view.key != ('field', 'object', 'angle') and max_field > 61.0:
        issues.append(Issue(IssueType.HighFieldOfView, max_field))
    
    conj = opm.specsheet.conjugate_type
    if conj != "infinite":
        issues.append(Issue(IssueType.ConjugateFinite, conj))
    
    return dict(max_field=max_field, conjugate=conj), issues

def examine_opm(opm, name, do_save_image=False, do_structure=True, do_diffmodel=False, do_rtpars=True, do_spot=False, do_spec=False, do_restored=False, default_wl=550.0):
    sm  = opm['seq_model']
    osp = opm['optical_spec']
    pm = opm['parax_model']
    em = opm['ele_model']
    pt = opm['part_tree']
    
    issues = []
    
    if do_save_image:
        save_system_figure(opm, name)

    structure = dict()
    if do_structure:
        structure, _ = extract_structure(opm, default_wl)
        if any([t < 0.0 for t in structure['t_list']]): # type: ignore
            issues.append(Issue(IssueType.NegativeThickness, structure['t_list']))
    
    spot = dict()
    if do_spot:
        spot, spot_issues = calculate_spot_diagram(opm, default_wl, fov=5.0)
        issues += spot_issues
    
    if do_diffmodel:
        try:
            model = differentiable_model(opm, default_wl)
        except Exception as e:
            sh.copy2(name, "database/diff_crashes/")

    pars = dict()
    if do_rtpars:
        efl_r, epd_r = calculate_pars(opm, 620.0)
        efl_b, epd_b = calculate_pars(opm, 390.0)
        pars = dict(efl_r=efl_r, epd_r=epd_r, efl_b=efl_b, epd_b=epd_b)
    
    spec = dict()
    if do_spec:
        spec, spec_issues = extract_spec(opm)
        issues += spec_issues
    
    restored = None
    if do_restored and do_structure and do_rtpars:
        _, epd = calculate_pars(opm, default_wl)
        restored = model_from_parameters(epd=epd, **structure)
    
    return dict(structure=structure, pars=pars, name=name, spec=spec, spot=spot, restored=restored), issues

def diagnostic(path_list, ls_list):
    N_total = len(path_list)
    opm_list = [ls.opm for ls in ls_list if ls is not None]
    N_opm = len(opm_list)
    
    print(f"- Out of {N_total}, {N_opm} were parsed correctly, {N_total-N_opm} could have parsing error, not found materials, or different structure than expected")

    def allowed_profiles_count(prof_list):
        only_in_list = [o for o in opm_list if all([ifc.profile.__class__.__name__ in prof_list for ifc in o['seq_model'].ifcs])]
        return len(only_in_list)
    
    print("Spherical ", allowed_profiles_count(["Spherical"]))
    print("Spherical+Conic ", allowed_profiles_count(["Spherical", "Conic"]))
    print("Spherical+Conic+EvenPolynomial ", allowed_profiles_count(["Spherical", "Conic", "EvenPolynomial"]))
    print("Spherical+Conic+EvenPolynomial+RadialPolynomial ", allowed_profiles_count(["Spherical", "Conic", "EvenPolynomial", "RadialPolynomial"]))



def signal_aspheric(ls_list: List[LensSystem]):
    for ls in ls_list:
        if ls.opm is not None:
            st = ro_utils.surface_types(ls.opm)
            if st != {"Spherical"}:
                ls.issues.append(Issue(IssueType.AsphericSurfaces, st))


def parse_zemax_files_rayoptics(paths, reprocess=False, default_wl=550.0):
    ls_list = []
    errors = []
    for p in paths:
        with open(p, "rb") as f:
            # ugly hack to parse utf-16
            if f.read(1) == b"\xff": # utf-16 little endian
                f.seek(0)
                text = f.read().decode("utf-16")
            else:
                text = f.read().decode()
                
        ls = LensSystem(p, text, None, [], dict(), False)
        try:
            res = open_model(p, info=True)
            res = cast(Tuple[OpticalModel, dict], res)
            if res is None:
                ls.issues.append(Issue(IssueType.Parse, ""))
                continue
            opm, _ = res
            #assert opm.system_spec.dimensions == "mm", "system_not_in_mm"
            if reprocess:
                repr_struct, _ = extract_structure(opm, default_wl)
                _, epd = calculate_pars(opm, default_wl)
                repr_model = model_from_parameters(epd=epd, **repr_struct)
                opm = repr_model
            ls.opm = opm
        except Exception as e:
            name = e.__class__.__name__
            print("ERROR", p, name)
            ls.issues.append(Issue(IssueType.Crash, name))
            errors.append((p,e))
        finally:
            ls_list.append(ls)
    return ls_list, errors


class SeqParser(object):
    """
    Takes a string with the system description and outputs surface by surface
    """
    regex = re.compile("(c)(g)?(t)(s)?")
    def __init__(self, seq: str, 
                 c_list: Sequence[float], s_list, 
                 n_list: Sequence[float], 
                 v_list: Optional[Sequence[Optional[float]]], 
                 t_list: Sequence[float],
                 ec_list: Sequence[float], 
                 a_matrix: Sequence[Sequence[float]], 
                 sd_list: Optional[Sequence[Optional[float]]] = None) -> None:
        
        @dataclass
        class IndexList(object): # list with pointer to it, like an iterator
            idx: int
            seq: Sequence[Any]
            
        self.seq = seq
        self.pos = 0
        if v_list is None:
            v_list = [None for _ in n_list]
        if sd_list is None:
            sd_list = [None for _ in c_list]
        self.lists = dict([(k, IndexList(0, l)) for k,l in zip(("c", "s", "n", "v", "t", "ec", "asph_l", "sd"), 
                                                               (c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, sd_list))])
        self.parts_count = 0
    
    def advance_list(self, k):
        l = self.lists[k]
        value = l.seq[l.idx]
        l.idx += 1
        return value
            
    def next(self):
        if self.pos >= len(self.seq):
            return True, None, None, None, None, None, None, None, None, None
        match_res = re.match(self.regex, self.seq[self.pos:])
        if match_res is None:
            raise ValueError("seq should be (cg?ts?)*")
        _, advanced = match_res.span()
        _, g_exists, _, s_exists = [g is not None for g in match_res.groups()]
        self.pos += advanced

        n, v, s = None, None, None
        c, t, ec, al, sd = [self.advance_list(ch) for ch in ("c", "t", "ec", "asph_l", "sd")]
        
        if g_exists:
            n, v = [self.advance_list(ch) for ch in ("n", "v")]
        
        if s_exists:
            s = self.advance_list("s")
        parts_count = self.parts_count
        self.parts_count += 1
        return False, parts_count, c, t, n, v, s, ec, al, sd


def model_from_parameters(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, epd, 
                          default_wl=550.0, fields=None, conjugate=1e10):
    """
    conjugate != 1e10 is not default
    """
    if conjugate < 1e9:
        fov_conjugate_type = "height"
    else:
        fov_conjugate_type = "angle"
    opm = OpticalModel()
    osp = opm['optical_spec']
    sm  = opm['seq_model']
    osp['pupil'] = PupilSpec(osp, key=['object', 'pupil'], value=epd)
    osp['wvls'] = WvlSpec([(default_wl, 1.0)], ref_wl=0)
    opm.radius_mode = True
    sm.gaps[0].thi=conjugate # rayoptics automatically considers huge initial object distances as infinite conjugate
    
    parts = []
    stop_idx = None
    stop_sd = None
    parser = SeqParser(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix)
    while True:
        eof, parts_count, c, t, n, v, s, ec, al, _ = parser.next()
        if eof:
            break

        # process air
        if n is None:
            n = 1.0
            v = 0.0
        
        # process stop
        if s is not None:
            stop_idx = parts_count
            stop_sd = s
        parts.append((c, n, t, v, ec, al))
        
    for c_,n_,t_,v_, ec_,al_ in parts:
        #sm.gaps[0].thi = 1
        r_ = 1/c_ if c_ != 0.0 else 0.0
        if v_ == 0.0:
            sm.add_surface([r_, t_, n_])
        else:
            sm.add_surface([r_, t_, n_, v_])
        if surface_type_from_coeffs(ec_, al_) == "c":
            new_profile = profiles.mutate_profile(sm.ifcs[sm.cur_surface].profile, 'Conic')
            new_profile.cc = ec_ - 1.0
            sm.ifcs[sm.cur_surface].profile = new_profile
        elif surface_type_from_coeffs(ec_, al_) == "e":
            new_profile = profiles.mutate_profile(sm.ifcs[sm.cur_surface].profile, 'EvenPolynomial')
            new_profile.cc = ec_ - 1.0
            new_profile.coefs = []
            for coef in al_[1::2]:
                new_profile.coefs.append(float(coef))
            sm.ifcs[sm.cur_surface].profile = new_profile
        elif surface_type_from_coeffs(ec_, al_) == "r":
            new_profile = profiles.mutate_profile(sm.ifcs[sm.cur_surface].profile, 'RadialPolynomial')
            new_profile.cc = ec_ - 1.0
            new_profile.coefs = []
            for _, coef in zip(range(20), al_):
                new_profile.coefs.append(float(coef))
            sm.ifcs[sm.cur_surface].profile = new_profile
            
    if stop_idx is not None:
        sm.stop_surface = stop_idx+1
    opm.update_model(build="rebuild")
    create_specsheet_from_model(opm) # not sure if necessary
    if fields is not None:
        ro_utils.setup_opm_fovsↆ(opm, fields, conjugate=fov_conjugate_type)
    opm.update_model()
    
    # object position? infinity?
    return opm



def model_from_parameters_cote(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, 
                               object_height=1e0, use_lenses=False):
    path = raytracing.ImagingPath()
    path.objectHeight = object_height
    #path.append(raytracing.Space(d=object_height))
    parser = SeqParser(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix)
    prev_n = 1.0
    while True:
        eof, parts_count, c, t, n, v, s, ec, al, _ = parser.next()
        if eof:
            break
        R = 1/c if c != 0.0 else float("+Inf") # type: ignore
        if n is not None:
            path.append(raytracing.DielectricInterface(n1=prev_n, n2=n, R=R))
            prev_n = n
        else:
            n = 1.0
            path.append(raytracing.DielectricInterface(n1=prev_n, n2=n, R=R))
            prev_n = 1.0
        path.append(raytracing.Space(t))
    return path
        

def cote_save(imaging_path, file_path):
    imaging_path.display(filePath=file_path)
    

def examine_dataset(ls_list: List[LensSystem], **kwargs):
    for ls in ls_list:
        if ls.opm is not None:
            try:
                ls.data, new_issues = examine_opm(ls.opm, ls.path, **kwargs)
                ls.issues += new_issues
            except Exception as e:
                ls.issues.append(Issue(IssueType.ExamineCrash, ""))
        
def seq2str(seq):
    return ",".join([str(s) for s in seq])

def write_csv(data, csv_file):
    with open(csv_file, 'w', newline='') as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(['name', 'efl', 'efl_blue', 'epd', 'epd_blue', 'c', 'n', 'v', 's', 't', 'sequence'])
        for d in data:
            name, efl, efl_blue, epd, epd_blue, c, n, v, s, t, sequence = (d['name'], 
                                                                            d['pars']['efl_r'], d['pars']['efl_b'],
                                                                            d['pars']['epd_r'], d['pars']['epd_b'],
                                                                            seq2str(d['structure']['c_list']),
                                                                            seq2str(d['structure']['n_list']),
                                                                            seq2str(d['structure']['v_list']),
                                                                            seq2str(d['structure']['s_list']),
                                                                            seq2str(d['structure']['t_list']),
                                                                            d['structure']['seq'])
            
            # sanity check
            check_tuple = (('c', 'c_list'), ('g', 'n_list'), ('g', 'v_list'), ('s', 's_list'), ('t', 't_list'),)
            for letter, list_name in check_tuple:
                assert sequence.count(letter) == len(d['structure'][list_name]), f"{letter} {list_name} len mismatch"
            
            writer.writerow([name, efl, efl_blue, epd, epd_blue, c, n, v, s, t, sequence])

            
if __name__ == "__main__":
    paths = []
    for r,dns,fns in os.walk("./database"):
        for fn in fns:
            if fn.endswith(".zmx"):
                paths.append(os.path.join(r,fn))
    ls_list, errs = parse_zemax_files_rayoptics(paths)
    signal_aspheric(ls_list)
    import pickle
    # with open("ls2.pkl", "rb") as f:
    #     ls_list = pickle.load(f)
    # breakpoint()
    examine_dataset(ls_list, do_spot=False, do_spec=True, do_restored=True)
    data = [ls.data for ls in ls_list if len(ls.data) > 0]
    # os.makedirs("database/images/noissues")

    # for ls in ls_list:
    #     if len(ls.issues) == 0:
    #         try:
    #             save_system_figure(ls.opm, ls.path, "database/images/noissues")
    #         except Exception:
    #             print("ERROR FOR ", ls.path)
    
    # aspheric
    # st = [(ls,ro_utils.surface_types(ls.opm)) for ls in ls_list if ls.opm is not None]
    # ls_l_a = [ls for ls,cl in st if 'RadialPolynomial' in cl]
    breakpoint()

"""
Issues:

### Errors that crash RayOptics during zemax read
- ZeroDivisionError - it happens when ABBE number is zero, it crashes
- IndexError - something with the stop
- AttributeError - something in `handle_aperture_data`, probably that ThinLens has no aperture? In other samples a parttree that has no parent?
- ValueError - invalid number, such as `-6.03510E-08??` (the question marks are the problem)

### Error during "examine" may happen during raytracing if the wavelength is not what the lens is designed for
(usually IndexError)

## On our dataset

errors:

DB 1:
- Out of 916, 879 were parsed correctly, 37 could have parsing error, not found materials, or different structure than expected
Spherical  658
Spherical+Conic  662
Spherical+Conic+EvenPolynomial  859
Spherical+Conic+EvenPolynomial+RadialPolynomial  879

- we lost 9 additional models after requiring for an aperture stop in the middle


DB 2 (nd):
- Out of 11248, 8789 were parsed correctly, 2459 could have parsing error, not found materials, or different structure than expected
Spherical  7420
Spherical+Conic  7508
Spherical+Conic+EvenPolynomial  8226
Spherical+Conic+EvenPolynomial+RadialPolynomial  8226

---

after filtering for all the issues we got 27 "good" samples
"US02084714-1",
"US02076190-1",
"US02116264-1",
"US02158507-1",
"US02194413-1",
"US02325275-1",
"US02382669-1",
"US02441093-2",
"US02452909-1",
"US02458636-1",
"US02576436-1",
"US02601367-1",
"US02622479-1",
"US02622480-1",
"US02670659-2",
"US02720814-1",
"US02731884-1",
"US02772601-2",
"US02799207-1",
"US02824492-3",
"US02906173-1",
"US02959102-1",
"US03038380-1",
"US03887269-1",
"US04251133-1",
"US07054076-1",
"US08233223-1",
---
"""