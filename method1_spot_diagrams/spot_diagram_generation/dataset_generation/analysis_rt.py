import sys
import raytracing as rt
import DiffOptics.diffoptics as do
import numpy as np
import dataset_generation.system_representation as sr
import dataset_generation.rayoptics_mine as rm

"""
chief ray
marginal rays

- chief ray for height y at object is the ray that goes through the center of the aperture stop.
- principal ray, is the chief ray for the height y at the edge of the field of view
- marginal rays for a height y at object are the rays that hit the upper and lower
    edges of the aperture stop. There are always two marginal rays for any
    point on the object.  They are symmetric on either side of the optic axis
    only when y=0, in which case they are called the axial rays
- axial ray of the system, also known as the marginal ray for a point on axis (y=0) at the object
- field stop is the aperture that limits the image size
- field of view is the length visible before the chief
        rays on either side are blocked by the field stop.
"""

def polar_coords(ϑ, φ):
    r = np.zeros(3)
    r[0] = np.cos(ϑ)*np.sin(φ)
    r[1] = np.sin(ϑ)
    r[2] = np.cos(ϑ)*np.cos(φ)
    return r

def model_from_parameters_sizes_rt(seq, c_list, s_list, n_list, v_list, t_list, 
                                       ec_list, a_matrix, sd_list, wl_nm, obj_distance, verbose=True):
    """
    model with sd_list (semidiameter) -> rt paraxial model + new sequence with stop and s_list
    
    ugly: takes s_list but it doesn't really use it
    """
    path = rt.ImagingPath()
    path.append(rt.Space(obj_distance))
    parser = sr.SeqParser(seq, c_list, s_list, n_list, v_list, t_list, ec_list, a_matrix, sd_list=sd_list)
    cur_n = 1.0
    cur_v = 0.0
    new_seq = []
    while True:
        eof, parts_count, c, t, n, v, s, ec, al, sd = parser.next()
        if eof:
            break

        # process air
        if n is None:
            n = 1.0
            new_seq = new_seq + ["ct"]
        else:
            new_seq = new_seq + ["cgt"]
        if v is None:
            v = 0.0
        path.append(rt.DielectricInterface(rm.buchdal_2_n(cur_n, cur_v, wl_nm), 
                                               rm.buchdal_2_n(n, v, wl_nm),
                                               1/c if c != 0.0 else float("+Inf"),
                                               sd*2))
        path.append(rt.Space(t, rm.buchdal_2_n(n, v, wl_nm))) # type:ignore
        cur_v = v
        cur_n = n
    a_stop, i = rt_aperture_stop(path)
    new_seq[i] = new_seq[i] + "s"
    s_list = [sd_list[i]]
    new_seq = "".join(new_seq)
    if verbose:
        print(f"The stop is in the {i}th interface at distance {a_stop.z}")
    
    
        
    # height = 5.0
    # d_max, d_min = rt_max_dirs(path, height)
    # dir_theta = -0.2 # z-y plane, 0 is z axis, pi/2 y axis
    
    
    # opm_max_fov, global_parameters, path_, stop_idx2, flds, flds_computed = rm.dlo_params(**dict(c_list=c_list, t_list=t_list, s_list=s_list, seq=new_seq, ec_list=ec_list, v_list=v_list, n_list=n_list, a_matrix=a_matrix), fovs=[0.0], wvls=[550.0], central_wvl_idx=0, epd=8.0)
    # path_[0][0].t = 10.0
    # path_[0][2].translation[2] = 10.0
    # interfaces = [path_[0][1]] + [rm.Interface(max_aperture=sd_list[i], geometry=intf.geometry, transmission_type=intf.transmission_type, additional_data={}) for _, intf,_ in path_[1:-1]] + [path_[-1][1]]
    # path_2 = [(g, itfx, t) for (g, _, t), itfx in zip(path, interfaces)]
    # pt0 = np.array([0.0, 5.0, 0.0])
    # dir0 = polar_coords(dir_theta, 0.0)
    # rp = rm.trace(path_2, pt0, dir0, 550.0, 0)
    # p = rp.ray[-1].p
    return path, new_seq, s_list

def rt_epd(path):
    return path.entrancePupil().diameter

def rt_max_height(path):
    return path.fieldOfView()/2

def rt_max_dirs(path, height):
    mr = path.marginalRays(height)
    return mr.down.theta, mr.up.theta

def rt_aperture_stop(path):
    if not path.hasFiniteApertureDiameter():
        return rt.Stop(z=None, diameter=float('+Inf'))
    else:
        ray = rt.Ray(y=0, theta=0.1)  # Any ray angle will do
        rayTrace = trace_element(path, ray)

        maxRatio = 0.0
        apertureStopPosition = 0
        apertureStopDiameter = float("+Inf")
        apertureStopIndex = 0

        for ray, i in rayTrace:
            ratio = abs(ray.y / ray.apertureDiameter)
            if ratio > maxRatio:
                apertureStopPosition = ray.z
                apertureStopDiameter = ray.apertureDiameter
                maxRatio = ratio
                apertureStopIndex = i

        interface_idx = apertureStopIndex // 2 # counting interfaces from 0 this is the last interface where the stop is, the stop may be here or in the gap afterwards
        return rt.Stop(z=apertureStopPosition, diameter=apertureStopDiameter), interface_idx

def trace_element(path, inputRay):
    """Trace the input ray from first element until after the last element,
    indicating if the ray was blocked or not.

    Parameters
    ---------
    inputRay : object of ray class
        A ray with height y and angle theta

    Returns
    -------
    rayTrace : object of ray class
        Returns a ray trace (i.e. [Ray()]) starting with inputRay, followed by
        the ray after each element.

    See Also
    --------
    raytracing.Matrix.traceThrough
    raytracing.Matrix.mul_ray

    Notes
    -----
    If an element is composed of sub-elements, the ray will also be traced in several steps.
    If any element blocks the ray, it will be indicated.

    """
    if not isinstance(inputRay, (rt.Ray, rt.GaussianBeam)):
        raise TypeError("'inputRay' must be a Ray or a GaussianBeam {0}".format(inputRay))
    ray = inputRay
    rayTrace = [(ray,-1)]
    for i, element in enumerate(path.elements):
        rayTraceInElement = element.trace(ray)
        rayTrace.extend([(rt, i) for rt in rayTraceInElement])
        ray = rayTraceInElement[-1]  # last


    return rayTrace