import typing
from dataclasses import dataclass
import numpy as np
import enum

@dataclass
class RaySegMine(object):
    """ ray intersection and transfer data
    """
    p: typing.Any # the point of incidence
    d: typing.Any # ray direction cosine following the interface
    dst: float # geometric distance to next point of incidence
    nrml: typing.Any # surface normal vector at the point of incidence

@dataclass
class RayPkgMine(object):
    """ Ray and optical path length, plus wavelength
    """
    ray: typing.List[RaySegMine] # list of RaySegMines
    op: float # optical path length between pupils
    wvl: float # wavelength (in nm) that the ray was traced in
    

class TransmissionType(enum.Enum):
    DUMMY = enum.auto()
    REFRACT = enum.auto()
    REFLECT = enum.auto()

class GeometryType(enum.Enum):
    SPHERICAL = enum.auto()
    CONIC = enum.auto()
    EVEN_POLY = enum.auto()
    GENERAL_POLY = enum.auto()


@dataclass
class Geom(object):
    geometry_type: GeometryType
    cv: float
    ec: float
    a: np.ndarray

class TransformType(enum.Enum):
    ENTRANCE = enum.auto()
    ENTRANCE_EXIT_REV = enum.auto()

@dataclass
class LocalTransform(object):
    rotation: np.ndarray
    translation: np.ndarray

@dataclass
class Interface(object):
    max_aperture: float
    geometry: Geom
    transmission_type: TransmissionType
    additional_data: typing.Dict # phase_element, original ifc, z_dir, clear_aperures

@dataclass
class Gap_wv(object):
    t: float
    n: np.ndarray


@dataclass
class FieldParams(object):
    # defined
    field_x: float
    field_y: float
    vlx: float
    vly: float
    vux: float
    vuy: float

Path = typing.Sequence[typing.Tuple[typing.Optional[Gap_wv], Interface, LocalTransform]] # last gap does not exist so it's optional
PathIterator = typing.Iterator[typing.Tuple[typing.Optional[Gap_wv], Interface, LocalTransform]]

ElementStruct = typing.List[typing.List[int]]

# could be a namedtuple
@dataclass
class RefSphere(object):
    image_pt: np.ndarray
    ref_dir: np.ndarray
    ref_sphere_radius: float

@dataclass
class ChiefRayPkg(object):
    #    - chief_ray: chief_ray, chief_ray_op, wvl
    #         - cr_exp_seg: chief ray exit pupil segment (pt, dir, dist)
    # exp_pt, exp_dir, exp_dst, interface, b4_pt, b4_dir
    ray_pkg: RayPkgMine
    exp_pt: np.ndarray
    exp_dir: np.ndarray
    exp_dst: np.ndarray
    interface: Interface
    b4_pt: np.ndarray
    b4_dir: np.ndarray

@dataclass
class FieldComputed(object):
    chief_ray: ChiefRayPkg
    ref_sphere: RefSphere
    aim_pt: np.ndarray


@dataclass
class Grid(object):
    start: np.ndarray
    stop: np.ndarray
    rays: int