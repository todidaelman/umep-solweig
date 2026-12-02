from __future__ import division
import numpy as np


def shade_on_walls(azimuth, aspect, walls, dsm, f, shvoveg):
    # wall shadows wall parameterization
    wallbol = (walls > 0).astype(float)

    # Removing walls in shadow due to selfshadowing
    azilow = azimuth - np.pi / 2
    azihigh = azimuth + np.pi / 2
    if azilow >= 0 and azihigh < 2 * np.pi:  # 90 to 270  (SHADOW)
        facesh = (
            np.logical_or(aspect < azilow, aspect >= azihigh).astype(float)
            - wallbol
            + 1
        )  # TODO check
    elif azilow < 0 and azihigh <= 2 * np.pi:  # 0 to 90
        azilow = azilow + 2 * np.pi
        facesh = (
            np.logical_or(aspect > azilow, aspect <= azihigh) * -1 + 1
        )  # (SHADOW)
    elif azilow > 0 and azihigh >= 2 * np.pi:  # 270 to 360
        azihigh -= 2 * np.pi
        facesh = (
            np.logical_or(aspect > azilow, aspect <= azihigh) * -1 + 1
        )  # (SHADOW)

    shvo = f - dsm  # building shadow volume
    facesun = np.logical_and(
        facesh + (walls > 0).astype(float) == 1, walls > 0
    ).astype(float)
    wallsun = np.copy(walls - shvo)
    wallsun[wallsun < 0] = 0
    wallsun[facesh == 1] = 0  # Removing walls in "self"-shadow
    wallsh = np.copy(walls - wallsun)

    wallshve = shvoveg * wallbol
    wallshve = wallshve - wallsh
    wallshve[wallshve < 0] = 0
    id = np.where(wallshve > walls)
    wallshve[id] = walls[id]
    wallsun = wallsun - wallshve  # problem with wallshve only
    id = np.where(wallsun < 0)
    wallshve[id] = 0
    wallsun[id] = 0

    return wallsh, wallsun, wallshve, facesh, facesun


def shadowingfunction_wallheight_23(
    a,
    vegdem,
    vegdem2,
    azimuth,
    altitude,
    scale,
    amaxvalue,
    bush,
    walls,
    aspect,
    walls_scheme=False,
    aspect_scheme=False,
):
    """
    This function calculates shadows on a DSM and shadow height on building
    walls including both buildings and vegetion units.
    New functionallity to deal with pergolas, August 2021

    INPUTS:
    a = DSM
    vegdem = Vegetation canopy DSM (magl)
    vegdem2 = Trunkzone DSM (magl)
    azimuth and altitude = sun position
    scale= scale of DSM (1 meter pixels=1, 2 meter pixels=0.5)
    walls= pixel row 'outside' buildings. will be calculated if empty
    aspect=normal aspect of walls

    OUTPUT:
    sh=ground and roof shadow

    wallsh = height of wall that is in shadow
    wallsun = hieght of wall that is in sun

    original Matlab code:
    Fredrik Lindberg 2013-08-14
    fredrikl@gvc.gu.se

    :param a:
    :param vegdem:
    :param vegdem2:
    :param azimuth:
    :param altitude:
    :param scale:
    :param amaxvalue:
    :param bush:
    :param walls:
    :param aspect:
    :return:
    """

    # conversion
    degrees = np.pi / 180.0
    azimuth *= degrees
    altitude *= degrees

    # measure the size of the image
    sizex = np.shape(a)[0]
    sizey = np.shape(a)[1]

    # initialise parameters
    dx = 0
    dy = 0
    dz = 0
    temp = np.zeros((sizex, sizey))
    tempvegdem = np.zeros((sizex, sizey))
    tempvegdem2 = np.zeros((sizex, sizey))
    templastfabovea = np.zeros((sizex, sizey))
    templastgabovea = np.zeros((sizex, sizey))
    bushplant = bush > 1
    sh = np.zeros((sizex, sizey))  # shadows from buildings
    vbshvegsh = np.copy(sh)  # vegetation blocking buildings
    vegsh = np.add(
        np.zeros((sizex, sizey)), bushplant, dtype=float
    )  # vegetation shadow
    f = np.copy(a)
    shvoveg = np.copy(vegdem)  # for vegetation shadowvolume
    # g = np.copy(sh)

    # other loop parameters
    pibyfour = np.pi / 4
    threetimespibyfour = 3 * pibyfour
    fivetimespibyfour = 5 * pibyfour
    seventimespibyfour = 7 * pibyfour
    sinazimuth = np.sin(azimuth)
    cosazimuth = np.cos(azimuth)
    tanazimuth = np.tan(azimuth)
    signsinazimuth = np.sign(sinazimuth)
    signcosazimuth = np.sign(cosazimuth)
    dssin = np.abs(1 / sinazimuth)
    dscos = np.abs(1 / cosazimuth)
    tanaltitudebyscale = np.tan(altitude) / scale

    index = 0

    # new case with pergola (thin vertical layer of vegetation), August 2021
    dzprev = 0

    # main loop
    while (amaxvalue >= dz) and (np.abs(dx) < sizex) and (np.abs(dy) < sizey):
        if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
            (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
        ):
            dy = signsinazimuth * index
            dx = -1 * signcosazimuth * np.abs(np.round(index / tanazimuth))
            ds = dssin
        else:
            dy = signsinazimuth * np.abs(np.round(index * tanazimuth))
            dx = -1 * signcosazimuth * index
            ds = dscos

        # note: dx and dy represent absolute values while ds is an incremental
        # value
        dz = (ds * index) * tanaltitudebyscale
        tempvegdem[0:sizex, 0:sizey] = 0
        tempvegdem2[0:sizex, 0:sizey] = 0
        temp[0:sizex, 0:sizey] = 0
        templastfabovea[0:sizex, 0:sizey] = 0.0
        templastgabovea[0:sizex, 0:sizey] = 0.0
        absdx = np.abs(dx)
        absdy = np.abs(dy)
        xc1 = int((dx + absdx) / 2)
        xc2 = int(sizex + (dx - absdx) / 2)
        yc1 = int((dy + absdy) / 2)
        yc2 = int(sizey + (dy - absdy) / 2)
        xp1 = -int((dx - absdx) / 2)
        xp2 = int(sizex - (dx + absdx) / 2)
        yp1 = -int((dy - absdy) / 2)
        yp2 = int(sizey - (dy + absdy) / 2)

        tempvegdem[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dz
        tempvegdem2[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dz
        temp[xp1:xp2, yp1:yp2] = a[xc1:xc2, yc1:yc2] - dz

        f = np.fmax(f, temp)  # Moving building shadow
        # moving vegetation shadow volume
        shvoveg = np.fmax(shvoveg, tempvegdem)

        sh[f > a] = 1
        sh[f <= a] = 0
        fabovea = (tempvegdem > a).astype(int)  # vegdem above DEM
        gabovea = (tempvegdem2 > a).astype(int)  # vegdem2 above DEM

        # new pergola condition
        templastfabovea[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dzprev
        templastgabovea[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dzprev
        lastfabovea = templastfabovea > a
        lastgabovea = templastgabovea > a
        dzprev = dz
        vegsh2 = np.add(
            np.add(
                np.add(fabovea, gabovea, dtype=float), lastfabovea, dtype=float
            ),
            lastgabovea,
            dtype=float,
        )
        vegsh2[vegsh2 == 4] = 0.0
        # vegsh2[vegsh2 == 1] = 0. # This one is the ultimate question...
        vegsh2[vegsh2 > 0] = 1.0

        vegsh = np.fmax(vegsh, vegsh2)
        vegsh[vegsh * sh > 0] = 0
        # removing shadows 'behind' buildings
        vbshvegsh = np.copy(vegsh) + vbshvegsh

        index += 1

    sh = 1 - sh
    vbshvegsh[vbshvegsh > 0] = 1
    vbshvegsh = vbshvegsh - vegsh

    vegsh[vegsh > 0] = 1
    shvoveg = (shvoveg - a) * vegsh  # Vegetation shadow volume
    vegsh = 1 - vegsh
    vbshvegsh = 1 - vbshvegsh

    wallsh, wallsun, wallshve, facesh, facesun = shade_on_walls(
        azimuth, aspect, walls, a, f, shvoveg
    )

    if walls_scheme is not False:
        wallsh_, _, wallshve_, _, _ = shade_on_walls(
            azimuth, aspect_scheme, walls_scheme, a, f, shvoveg
        )

        shade_on_wall = wallsh_.copy()
        shade_on_wall[shade_on_wall < wallshve_] = wallshve_[
            shade_on_wall < wallshve_
        ]

    # shade_on_wall
    return (
        (
            vegsh,
            sh,
            vbshvegsh,
            wallsh,
            wallsun,
            wallshve,
            facesh,
            facesun,
            shade_on_wall,
        )
        if walls_scheme is not False
        else (vegsh, sh, vbshvegsh, wallsh, wallsun, wallshve, facesh, facesun)
    )


def _treecover_extinction(treecover, treecover_lut, vegetation):
    """
    Validate the tree cover inputs and build the per-pixel extinction raster.

    vegetation : (sizex, sizey) boolean array, True where there is a canopy
                 above the ground

    Returns
    -------
    tree_ids : (sizex, sizey) int64 array, 0 where there is no tree
    kcoef    : (sizex, sizey) float array, G * LAD [1/m] of the tree class in
               each pixel, 0 where there is no tree
    present  : sorted list of the tree ids that occur in the raster
    """
    if treecover_lut is None:
        raise ValueError(
            "treecover_lut must be provided when treecover is given"
        )
    treecover = np.asarray(treecover)
    if treecover.shape != vegetation.shape:
        raise ValueError(
            "treecover has shape {} but the DSM has shape {}".format(
                treecover.shape, vegetation.shape
            )
        )

    # everything that is not a positive id (0, negative, nodata, NaN) = no tree
    tree_ids = np.where(treecover > 0, treecover, 0).astype(np.int64)
    unclassified = vegetation & (tree_ids == 0)
    if unclassified.any():
        raise ValueError(
            "{} vegetation pixels have no tree id in treecover. With a tree "
            "cover raster, every pixel with a canopy needs a tree id "
            "> 0.".format(int(unclassified.sum()))
        )
    present, inverse = np.unique(tree_ids, return_inverse=True)

    lut = {int(key): value for key, value in treecover_lut.items()}
    missing = [int(tid) for tid in present if tid > 0 and int(tid) not in lut]
    if missing:
        raise ValueError(
            "treecover contains ids that are not in treecover_lut: {}".format(
                missing
            )
        )

    kcoef_present = np.zeros(present.shape[0])
    for i, tid in enumerate(present):
        if tid <= 0:
            continue
        lad = float(lut[int(tid)]["LAD"])
        g = float(lut[int(tid)].get("G", 0.5))
        if not (
            np.isfinite(lad) and lad >= 0.0 and np.isfinite(g) and g >= 0.0
        ):
            raise ValueError(
                "treecover_lut entry {} needs finite LAD >= 0 and G >= 0, "
                "got LAD={}, G={}".format(int(tid), lad, g)
            )
        kcoef_present[i] = g * lad

    kcoef = kcoef_present[inverse].reshape(tree_ids.shape)
    return tree_ids, kcoef, [int(tid) for tid in present if tid > 0]



def shadowingfunction_wallheight_23_treecover_centre(
    a,
    vegdem,
    vegdem2,
    azimuth,
    altitude,
    scale,
    amaxvalue,
    bush,
    walls,
    aspect,
    walls_scheme=False,
    aspect_scheme=False,
    *,
    treecover=None,
    treecover_lut=None,
    debug=False,
):
    """
    shadowingfunction_wallheight_23 with a per-pixel vegetation transmissivity
    from the Lambert-Beer law (transmissivity scheme 1).

    The path follows the legacy vegetation shadow test: each crown is compared 
    with the ray between the previous and the current pixel centre. 
    See shadowingfunction_wallheight_23_treecover for the full-pixel scheme.

    In other words, "centre" refers to how the shadow casting is identical to 
    shadowingfunction_wallheight_23: the first outputs are the same arrays 
    that function returns. On top of that, the slant path length of the ray 
    through the tree crowns is accumulated while the shadow volume is moved, 
    and converted to a transmissivity:

        T = exp(-sum(G * LAD * dL))

    Path length: at every step the vegetation shadow test checks whether the
    crown of the column the ray is passing (trunk zone DSM to canopy DSM)
    lies between the ray height at the previous step and the height at this
    step. The path length uses exactly the same stretch: the vertical overlap
    of the crown with it, divided by sin(altitude), is the slant path dL
    through that column. The path therefore covers the same pixels as the
    vegetation shadow.

    Assumed path: where the shadow test finds a crown but the overlap is
    zero, the thickness of the crown along the ray is unknown. This happens
    for a canopy without thickness (canopy DSM = trunk zone DSM), for a bush
    pixel's own column (trunk zone 0) and when the crown base is exactly at
    the ray height. Half of the longest path through one cell is then used:

        dL = 0.5 * min(dz_step, pixel size) / sin(altitude)

    limited to the crown depth where the crown has one. A pixel in vegetation
    shadow therefore always has a path > 0.

    INPUTS (in addition to shadowingfunction_wallheight_23, keyword only):
    treecover = tree id raster, same shape as the DSM. Values <= 0 = no tree.
    treecover_lut = dict {tree id: {"LAD": leaf area density [m2/m3],
                                    "G": leaf projection function [-]}}
                    "G" is optional and defaults to 0.5 (spherical leaf angle
                    distribution). Every id in treecover needs an entry,
                    and every pixel with a canopy needs a tree id.
    debug = if True, also return the path length per tree id and the assumed
            part of the path length.

    OUTPUT:
    Without treecover: exactly the output of shadowingfunction_wallheight_23.

    With treecover, the output of shadowingfunction_wallheight_23 followed by
    tree_transmissivity = T, 1 where the pixel is not in vegetation shadow
                          (vegsh == 1), exp(-sum(G * LAD * dL)) elsewhere
    L_total = total slant path length through tree crowns [m], measured and
              assumed. It is not reset where the vegetation shadow is removed
              behind buildings.
    and, if debug is True,
    tree_pathlength_overlap = dict {tree id: path length through that id [m]}
                              for the ids that occur in treecover
    L_assumed = the part of L_total that was assumed, not measured [m]

    Notes:
    - vegdem and vegdem2 are absolute heights (same datum as a), as in
      shadowingfunction_wallheight_23.
    - A ValueError is raised if a pixel with a canopy has no tree id.
    - altitude must be > 0.

    Todi Daelman, Ghent University, 2026
    """

    if treecover is None:
        return shadowingfunction_wallheight_23(
            a,
            vegdem,
            vegdem2,
            azimuth,
            altitude,
            scale,
            amaxvalue,
            bush,
            walls,
            aspect,
            walls_scheme,
            aspect_scheme,
        )

    # conversion
    degrees = np.pi / 180.0
    azimuth = azimuth * degrees
    altitude = altitude * degrees

    # measure the size of the image
    sizex = np.shape(a)[0]
    sizey = np.shape(a)[1]

    # tree cover: per-pixel extinction coefficient G * LAD
    if not (0.0 < altitude <= np.pi / 2 + 1e-6):
        raise ValueError(
            "the sun altitude must be between 0 (excluded) and 90 degrees "
            "to calculate the tree transmissivity"
        )
    vegetation = vegdem > a
    tree_ids, kcoef, present_ids = _treecover_extinction(
        treecover, treecover_lut, vegetation
    )

    # initialise parameters
    dx = 0
    dy = 0
    dz = 0
    temp = np.zeros((sizex, sizey))
    tempvegdem = np.zeros((sizex, sizey))
    tempvegdem2 = np.zeros((sizex, sizey))
    templastfabovea = np.zeros((sizex, sizey))
    templastgabovea = np.zeros((sizex, sizey))
    bushplant = bush > 1
    sh = np.zeros((sizex, sizey))  # shadows from buildings
    vbshvegsh = np.copy(sh)  # vegetation blocking buildings
    vegsh = np.add(
        np.zeros((sizex, sizey)), bushplant, dtype=float
    )  # vegetation shadow
    f = np.copy(a)
    shvoveg = np.copy(vegdem)  # for vegetation shadowvolume

    # other loop parameters
    pibyfour = np.pi / 4
    threetimespibyfour = 3 * pibyfour
    fivetimespibyfour = 5 * pibyfour
    seventimespibyfour = 7 * pibyfour
    sinazimuth = np.sin(azimuth)
    cosazimuth = np.cos(azimuth)
    tanazimuth = np.tan(azimuth)
    signsinazimuth = np.sign(sinazimuth)
    signcosazimuth = np.sign(cosazimuth)
    dssin = np.abs(1 / sinazimuth)
    dscos = np.abs(1 / cosazimuth)
    tanaltitudebyscale = np.tan(altitude) / scale

    index = 0

    # new case with pergola (thin vertical layer of vegetation), August 2021
    dzprev = 0

    # tree cover: the ray climbs dz_step per iteration. Where the vegetation
    # shadow test finds a crown but no path through it can be measured, half
    # of the longest path through one cell (one pixel wide and high) is
    # assumed, limited to the crown depth where the crown has one.
    if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
        (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
    ):
        dz_step = dssin * tanaltitudebyscale
    else:
        dz_step = dscos * tanaltitudebyscale
    inv_sin_alt = 1.0 / np.sin(altitude)
    half_cell = 0.5 * np.minimum(dz_step, 1.0 / scale)
    crown_depth = np.where(vegetation, vegdem - np.fmax(vegdem2, a), 0.0)
    assumed_overlap = np.where(
        crown_depth > 0, np.minimum(half_cell, crown_depth), half_cell
    )
    temp_treecover = np.zeros((sizex, sizey), dtype=np.int64)
    temp_kcoef = np.zeros((sizex, sizey))
    temp_dz_assumed = np.zeros((sizex, sizey))
    k_lambertbeer = np.zeros((sizex, sizey))  # optical depth sum(G*LAD*dL)
    L_total = np.zeros((sizex, sizey))  # slant path length through crowns
    if debug:
        tree_pathlength_overlap = {
            tid: np.zeros((sizex, sizey)) for tid in present_ids
        }
        L_assumed = np.zeros((sizex, sizey))  # assumed part of L_total

    # main loop
    while (amaxvalue >= dz) and (np.abs(dx) < sizex) and (np.abs(dy) < sizey):
        if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
            (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
        ):
            dy = signsinazimuth * index
            dx = -1 * signcosazimuth * np.abs(np.round(index / tanazimuth))
            ds = dssin
        else:
            dy = signsinazimuth * np.abs(np.round(index * tanazimuth))
            dx = -1 * signcosazimuth * index
            ds = dscos

        # note: dx and dy represent absolute values while ds is an incremental
        # value
        dz = (ds * index) * tanaltitudebyscale
        tempvegdem[0:sizex, 0:sizey] = 0
        tempvegdem2[0:sizex, 0:sizey] = 0
        temp[0:sizex, 0:sizey] = 0
        templastfabovea[0:sizex, 0:sizey] = 0.0
        templastgabovea[0:sizex, 0:sizey] = 0.0
        absdx = np.abs(dx)
        absdy = np.abs(dy)
        xc1 = int((dx + absdx) / 2)
        xc2 = int(sizex + (dx - absdx) / 2)
        yc1 = int((dy + absdy) / 2)
        yc2 = int(sizey + (dy - absdy) / 2)
        xp1 = -int((dx - absdx) / 2)
        xp2 = int(sizex - (dx + absdx) / 2)
        yp1 = -int((dy - absdy) / 2)
        yp2 = int(sizey - (dy + absdy) / 2)

        tempvegdem[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dz
        tempvegdem2[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dz
        temp[xp1:xp2, yp1:yp2] = a[xc1:xc2, yc1:yc2] - dz

        f = np.fmax(f, temp)  # Moving building shadow
        # moving vegetation shadow volume
        shvoveg = np.fmax(shvoveg, tempvegdem)

        sh[f > a] = 1
        sh[f <= a] = 0
        fabovea = (tempvegdem > a).astype(int)  # vegdem above DEM
        gabovea = (tempvegdem2 > a).astype(int)  # vegdem2 above DEM

        # new pergola condition
        templastfabovea[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dzprev
        templastgabovea[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dzprev
        lastfabovea = templastfabovea > a
        lastgabovea = templastgabovea > a

        dz_stretch = dz - dzprev  # tree cover: climbed since the last step
        dzprev = dz
        vegsh2 = np.add(
            np.add(
                np.add(fabovea, gabovea, dtype=float), lastfabovea, dtype=float
            ),
            lastgabovea,
            dtype=float,
        )
        vegsh2[vegsh2 == 4] = 0.0
        # vegsh2[vegsh2 == 1] = 0. # This one is the ultimate question...
        vegsh2[vegsh2 > 0] = 1.0

        vegsh = np.fmax(vegsh, vegsh2)
        vegsh[vegsh * sh > 0] = 0
        # removing shadows 'behind' buildings
        vbshvegsh = np.copy(vegsh) + vbshvegsh

        # tree cover: path length through the column the ray is passing now,
        # over the same stretch as the vegetation shadow test above: from the
        # ray height at the previous step to the height at this step. The
        # heights are relative to the previous step (templast...).
        temp_treecover[0:sizex, 0:sizey] = 0
        temp_kcoef[0:sizex, 0:sizey] = 0.0
        temp_dz_assumed[0:sizex, 0:sizey] = 0.0
        
        temp_treecover[xp1:xp2, yp1:yp2] = tree_ids[xc1:xc2, yc1:yc2]
        temp_kcoef[xp1:xp2, yp1:yp2] = kcoef[xc1:xc2, yc1:yc2]
        temp_dz_assumed[xp1:xp2, yp1:yp2] = assumed_overlap[xc1:xc2, yc1:yc2]
        # pixels for which the shadow test found the crown of this column
        hit = (vegsh2 > 0) & (temp_treecover > 0)

        if hit.any():
            if index == 0:
                # step 0: ray has no length
                # the shadow test found a crown that reachs the ground, 
                # but the overlap cannot be calculated, we assume it as:
                # one full step, limited to the crown depth
                dz_used = np.minimum(dz_step, templastfabovea - a)
                is_dz_calculated_mask = np.zeros_like(hit, dtype=bool)
            else:
                # step > 0: ray has length
                # the shadow test found a crown that overlaps with the ground, 
                # the overlap can be calculated as the vertical overlap of the crown with the ray stretch, limited to the crown depth
                crown_top_above_receiver = templastfabovea - a
                crown_base_above_receiver  = templastgabovea - a

                dz_overlap = np.minimum(dz_stretch, crown_top_above_receiver) - np.maximum(crown_base_above_receiver, 0.0)
                # 
                is_dz_calculated_mask = dz_overlap > 0

                
                dz_used = np.where(is_dz_calculated_mask, 
                                   dz_overlap, 
                                   temp_dz_assumed) # where we have no measurable overlap: the crown is above the ray stretch, we assume it as one half step

            dL = dz_used * hit * inv_sin_alt
            k_lambertbeer += temp_kcoef * dL
            L_total += dL
            if debug:
                for tid in present_ids:
                    tree_pathlength_overlap[tid] += dL * (temp_treecover == tid)
                L_assumed += dL * ~is_dz_calculated_mask

        index += 1

    sh = 1 - sh
    vbshvegsh[vbshvegsh > 0] = 1
    vbshvegsh = vbshvegsh - vegsh

    vegsh[vegsh > 0] = 1
    shvoveg = (shvoveg - a) * vegsh  # Vegetation shadow volume
    vegsh = 1 - vegsh
    vbshvegsh = 1 - vbshvegsh

    wallsh, wallsun, wallshve, facesh, facesun = shade_on_walls(
        azimuth, aspect, walls, a, f, shvoveg
    )

    if walls_scheme is not False:
        wallsh_, _, wallshve_, _, _ = shade_on_walls(
            azimuth, aspect_scheme, walls_scheme, a, f, shvoveg
        )

        shade_on_wall = wallsh_.copy()
        shade_on_wall[shade_on_wall < wallshve_] = wallshve_[
            shade_on_wall < wallshve_
        ]

    # tree cover: Lambert-Beer transmissivity, only inside vegetation shadow
    tree_transmissivity = np.exp(-k_lambertbeer)
    tree_transmissivity[vegsh > 0] = 1.0

    if walls_scheme is not False:
        result = (
            vegsh,
            sh,
            vbshvegsh,
            wallsh,
            wallsun,
            wallshve,
            facesh,
            facesun,
            shade_on_wall,
            tree_transmissivity,
            L_total,
        )
    else:
        result = (
            vegsh,
            sh,
            vbshvegsh,
            wallsh,
            wallsun,
            wallshve,
            facesh,
            facesun,
            tree_transmissivity,
            L_total,
        )

    if debug:
        result = result + (tree_pathlength_overlap, L_assumed)
    return result

def shadowingfunction_wallheight_23_treecover(
    a,
    vegdem,
    vegdem2,
    azimuth,
    altitude,
    scale,
    amaxvalue,
    bush,
    walls,
    aspect,
    walls_scheme=False,
    aspect_scheme=False,
    *,
    treecover=None,
    treecover_lut=None,
    debug=False,
):
    """
    shadowingfunction_wallheight_23 with a per-pixel vegetation transmissivity
    from the Lambert-Beer law (transmissivity scheme 1). The vegetation shadow
    follows from the path through the crowns and replaces the legacy
    vegetation shadow test. Building and wall shadows are as in
    shadowingfunction_wallheight_23.

        T = exp(-sum(G * LAD * dL))

    Path length: each step moves the surfaces one pixel towards the shaded
    pixel and lowers them by dz. The ray starts at the back edge of the
    shaded pixel (away from the sun), so over each column it climbs from dz
    to dz + dz_step, crossing the column edge to edge. The overlap of the
    crown (trunk zone DSM to canopy DSM, not below the shaded pixel) with
    that range, divided by sin(altitude), is dL. The shaded pixel's own
    column is crossed at the first step, so a crown reaching the ground
    (bush, hedge) shades the ground beneath it.

    Vegetation shadow: where dL > 0 at any step, removed where the pixel is
    in building shadow. Every pixel in vegetation shadow therefore has a
    calculated path length > 0. This is where it differs from the legacy 
    vegetation shadow test, which labels pixels as shadowed even if they 
    have no width.

    INPUTS (in addition to shadowingfunction_wallheight_23, keyword only):
    treecover = tree id raster, same shape as the DSM. Values <= 0 = no tree.
    treecover_lut = dict {tree id: {"LAD": leaf area density [m2/m3],
                                    "G": leaf projection function [-]}}
                    "G" is optional and defaults to 0.5 (spherical leaf angle
                    distribution). Every id in treecover needs an entry,
                    and every pixel with a canopy needs a tree id.
    debug = if True, also return the path length per tree id

    OUTPUT:
    Without treecover: the same outputs as shadowingfunction_wallheight_23, 
    with the vegetation shadow defined as above.

    With treecover, the outputs of shadowingfunction_wallheight_23 in the same
    order, with the vegetation shadow (and the outputs derived from it:
    vbshvegsh, the vegetation part of the wall shadows) as defined above,
    followed by
    tree_transmissivity = T, 1 where the pixel is not in vegetation shadow
                          (vegsh == 1), exp(-sum(G * LAD * dL)) elsewhere
    L_total = total slant path length through tree crowns [m]. It is not
              reset where the vegetation shadow is removed behind buildings.
    and, if debug is True,
    tree_pathlength_overlap = dict {tree id: path length through that id [m]}
                              for the ids that occur in treecover

    Notes:
    - vegdem and vegdem2 are absolute heights, as in
      shadowingfunction_wallheight_23.
    - The vegetation shadow differs from the legacy one by up to half a
      pixel at its edges: the legacy test compares each crown with the ray
      between the previous and the current pixel centre.
    - A crown without thickness (canopy DSM = trunk zone DSM, e.g. a pergola)
      cannot be crossed by the ray and casts no shadow.
    - A ValueError is raised if a pixel with a canopy has no tree id.
    - altitude must be > 0.

    Todi Daelman, Ghent University, 2026
    """

    # conversion
    degrees = np.pi / 180.0
    azimuth = azimuth * degrees
    altitude = altitude * degrees

    if not (0.0 < altitude <= np.pi / 2 + 1e-6):
        raise ValueError(
            "the sun altitude must be between 0 (excluded) and 90 degrees "
            "to calculate the tree transmissivity"
        )
    
    # measure the size of the image
    sizex = np.shape(a)[0]
    sizey = np.shape(a)[1]

    # initialise parameters
    dx = 0
    dy = 0
    dz = 0
    temp = np.zeros((sizex, sizey))
    tempvegdem = np.zeros((sizex, sizey))
    tempvegdem2 = np.zeros((sizex, sizey))

    sh = np.zeros((sizex, sizey))               # shadows from buildings
    vbshvegsh = np.copy(sh)                     # vegetation blocking buildings
    vegsh = np.zeros((sizex, sizey))            # vegetation shadow
    f = np.copy(a)                              # copy of DSM
    shvoveg = np.copy(vegdem)                   # for vegetation shadowvolume

    # other loop parameters
    pibyfour = np.pi / 4
    threetimespibyfour = 3 * pibyfour
    fivetimespibyfour = 5 * pibyfour
    seventimespibyfour = 7 * pibyfour
    sinazimuth = np.sin(azimuth)
    cosazimuth = np.cos(azimuth)
    tanazimuth = np.tan(azimuth)
    signsinazimuth = np.sign(sinazimuth)
    signcosazimuth = np.sign(cosazimuth)
    dssin = np.abs(1 / sinazimuth)
    dscos = np.abs(1 / cosazimuth)
    tanaltitudebyscale = np.tan(altitude) / scale

    index = 0

    if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
        (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
    ):
        dz_step = dssin * tanaltitudebyscale
    else:
        dz_step = dscos * tanaltitudebyscale
    inv_sin_alt = 1.0 / np.sin(altitude)
    
    vegetation = vegdem > a

    # tree cover scheme: per-pixel extinction coefficient G * LAD
    if treecover is not None:
        # validate the tree cover inputs and build the per-pixel extinction raster
        tree_ids, kcoef, present_ids = _treecover_extinction(
            treecover, treecover_lut, vegetation
        )
        # intializations
        temp_treecover = np.zeros((sizex, sizey), dtype=np.int64)       # array to store tree id of the column the ray is passing now
        temp_kcoef = np.zeros((sizex, sizey))                           # array to store the extinction coefficient of the column the ray is passing now
        k_lambertbeer = np.zeros((sizex, sizey))                        # array to store the lambert-beer coefficient sum(G*LAD*dL)
        L_total = np.zeros((sizex, sizey))                              # array to store the accumulated slant path length through crowns
        # optional treecover debugging mode
        if debug:
            # create dictionary to store the path length through each tree id, initialized to zero
            tree_pathlength_overlap = {
                tid: np.zeros((sizex, sizey)) for tid in present_ids
            }
        
    # main loop
    while (amaxvalue >= dz) and (np.abs(dx) < sizex) and (np.abs(dy) < sizey):
        if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
            (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
        ):
            dy = signsinazimuth * index
            dx = -1 * signcosazimuth * np.abs(np.round(index / tanazimuth))
            ds = dssin
        else:
            dy = signsinazimuth * np.abs(np.round(index * tanazimuth))
            dx = -1 * signcosazimuth * index
            ds = dscos

        # note: dx and dy represent absolute values while ds is an incremental
        # value
        dz = (ds * index) * tanaltitudebyscale
        tempvegdem[0:sizex, 0:sizey] = 0
        tempvegdem2[0:sizex, 0:sizey] = 0
        temp[0:sizex, 0:sizey] = 0

        # compute the shifted indices for the current step
        absdx = np.abs(dx)
        absdy = np.abs(dy)
        xc1 = int((dx + absdx) / 2)
        xc2 = int(sizex + (dx - absdx) / 2)
        yc1 = int((dy + absdy) / 2)
        yc2 = int(sizey + (dy - absdy) / 2)
        xp1 = -int((dx - absdx) / 2)
        xp2 = int(sizex - (dx + absdx) / 2)
        yp1 = -int((dy - absdy) / 2)
        yp2 = int(sizey - (dy + absdy) / 2)

        # shifted vegetation DEMs and building DEM for the current step
        tempvegdem[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dz
        tempvegdem2[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dz
        temp[xp1:xp2, yp1:yp2] = a[xc1:xc2, yc1:yc2] - dz

        # Moving building shadow
        f = np.fmax(f, temp)  

        # Moving vegetation shadow volume
        shvoveg = np.fmax(shvoveg, tempvegdem)

        ## building shadow: check if the shifted building DEM is above ground level
        sh[f > a] = 1
        sh[f <= a] = 0

        ## vegetation shade:
        # calculate the shifted canopy top and bottom
        dz_canopyshifted_top = tempvegdem - a
        dz_canopyshifted_bottom = tempvegdem2 - a
        # calculate the vertical overlap of the (shifted) canopy with the vertical step (dz_step), limited to the crown depth
        dz_overlap = np.minimum(dz_canopyshifted_top, dz_step) - np.maximum(dz_canopyshifted_bottom, 0.0)
        dz_overlap[dz_overlap < 0] = 0.0 # Remove any negative overlap

        # vegetation shade: the ray passes through this crown
        hit = dz_overlap > 0
        vegsh = np.fmax(vegsh, hit) # track the vegetation shadow
        vegsh[vegsh * sh > 0] = 0  # building shadow wins
        vbshvegsh = np.copy(vegsh) + vbshvegsh # vegetation blocking buildings

        if treecover is not None and dz_overlap.any():
            # shifted extinction coefficient for the current step
            temp_kcoef[0:sizex, 0:sizey] = 0.0                          # reset the kcoef array
            temp_kcoef[xp1:xp2, yp1:yp2] = kcoef[xc1:xc2, yc1:yc2]      # shift the kcoef array
            # accumulate k_lambertbeer and L_total where there is overlap
            dL = dz_overlap * inv_sin_alt
            L_total += dL
            k_lambertbeer += temp_kcoef * dL
            if debug: # debug mode: accumulate path length per tree id - adds computational cost: one more raster per tree id
                # shifted tree cover for the current step
                temp_treecover[0:sizex, 0:sizey] = 0                            # reset the tree cover array
                temp_treecover[xp1:xp2, yp1:yp2] = tree_ids[xc1:xc2, yc1:yc2]   # shift the tree cover array
                for tid in present_ids:
                    tree_pathlength_overlap[tid] += dL * (temp_treecover == tid)
        index += 1

    # finalize the shadow and vegetation shadow arrays
    sh = 1 - sh
    vbshvegsh[vbshvegsh > 0] = 1
    vbshvegsh = vbshvegsh - vegsh

    vegsh[vegsh > 0] = 1 # Vegetation shadow 0 = shadowed, 1 = not shadowed
    shvoveg = (shvoveg - a) * vegsh  # Vegetation shadow volume
    vegsh = 1 - vegsh
    vbshvegsh = 1 - vbshvegsh

    ### CONSTRUCTING OUTPUTS ###

    wallsh, wallsun, wallshve, facesh, facesun = shade_on_walls(
        azimuth, aspect, walls, a, f, shvoveg
    )

    if walls_scheme is not False:
        wallsh_, _, wallshve_, _, _ = shade_on_walls(
            azimuth, aspect_scheme, walls_scheme, a, f, shvoveg
        )

        shade_on_wall = wallsh_.copy()
        shade_on_wall[shade_on_wall < wallshve_] = wallshve_[
            shade_on_wall < wallshve_
        ]

    if walls_scheme is not False:
        result = (
            vegsh,
            sh,
            vbshvegsh,
            wallsh,
            wallsun,
            wallshve,
            facesh,
            facesun,
            shade_on_wall,
        )
    else:
        result = (
            vegsh,
            sh,
            vbshvegsh,
            wallsh,
            wallsun,
            wallshve,
            facesh,
            facesun,
        )

    # tree cover: Lambert-Beer transmissivity, only inside vegetation shadow
    if treecover is not None:
        tree_transmissivity = np.exp(-k_lambertbeer)
        tree_transmissivity[vegsh > 0] = 1.0
        result = result + (tree_transmissivity, L_total)
        if debug:
            result = result + (tree_pathlength_overlap,)

    return result
