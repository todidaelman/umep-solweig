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


def _treecover_extinction(treecover, treecover_lut, shape):
    """
    Validate the tree cover inputs and build the per-pixel extinction raster.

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
    if treecover.shape != tuple(shape):
        raise ValueError(
            "treecover has shape {} but the DSM has shape {}".format(
                treecover.shape, tuple(shape)
            )
        )

    # everything that is not a positive id (0, negative, nodata, NaN) = no tree
    tree_ids = np.where(treecover > 0, treecover, 0).astype(np.int64)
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
    from the Lambert-Beer law (transmissivity scheme 1).

    The shadow casting is identical to shadowingfunction_wallheight_23: the
    first outputs are the same arrays that function returns. On top of that,
    the slant path length of the ray through the tree crowns is accumulated
    while the shadow volume is moved, and converted to a transmissivity:

        T = exp(-sum(G * LAD * dL))

    Path length: at step `index` the ray from a pixel passes over the column
    `index` steps towards the sun and climbs dz_step. The vertical sweep of
    that step, centred on the ray height, is intersected with the crown band
    of the column (trunk zone DSM to canopy DSM); the overlap divided by
    sin(altitude) is the slant path dL through that column.

    INPUTS (in addition to shadowingfunction_wallheight_23, keyword only):
    treecover = tree id raster, same shape as the DSM. Values <= 0 = no tree.
    treecover_lut = dict {tree id: {"LAD": leaf area density [m2/m3],
                                    "G": leaf projection function [-]}}
                    "G" is optional and defaults to 0.5 (spherical leaf angle
                    distribution). Every id in treecover needs an entry.
    debug = if True, also return the path length per tree id.

    OUTPUT:
    Without treecover: exactly the output of shadowingfunction_wallheight_23.

    With treecover, the output of shadowingfunction_wallheight_23 followed by
    tree_transmissivity = T, 1 where the pixel is not in vegetation shadow
                          (vegsh == 1), exp(-sum(G * LAD * dL)) elsewhere
    L_total = total slant path length through tree crowns [m]. This is the
              raw geometric path: it is not reset outside the vegetation
              shadow or behind buildings.
    and, if debug is True,
    tree_pathlength_overlap = dict {tree id: path length through that id [m]}
                              for the ids that occur in treecover

    Notes:
    - vegdem and vegdem2 are absolute heights (same datum as a), as in
      shadowingfunction_wallheight_23.
    - The crown base is not allowed to lie below the ground of its own
      column. This only matters where the trunk zone is 0 (bushes).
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
    tree_ids, kcoef, present_ids = _treecover_extinction(
        treecover, treecover_lut, (sizex, sizey)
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

    # tree cover: the ray climbs dz_step per iteration and travels
    # dz_step / sin(altitude) through a column that it crosses completely
    if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
        (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
    ):
        dz_step = dssin * tanaltitudebyscale
    else:
        dz_step = dscos * tanaltitudebyscale
    halfstep = 0.5 * dz_step
    inv_sin_alt = 1.0 / np.sin(altitude)
    temp_treecover = np.zeros((sizex, sizey), dtype=np.int64)
    temp_kcoef = np.zeros((sizex, sizey))
    k_lambertbeer = np.zeros((sizex, sizey))  # optical depth sum(G*LAD*dL)
    L_total = np.zeros((sizex, sizey))  # slant path length through crowns
    if debug:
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

        # tree cover: path length through the column the ray is passing now.
        # Everything is relative to the moved surfaces, i.e. dz is already
        # subtracted from tempvegdem, tempvegdem2 and temp.
        temp_treecover[0:sizex, 0:sizey] = 0
        temp_kcoef[0:sizex, 0:sizey] = 0.0
        temp_treecover[xp1:xp2, yp1:yp2] = tree_ids[xc1:xc2, yc1:yc2]
        temp_kcoef[xp1:xp2, yp1:yp2] = kcoef[xc1:xc2, yc1:yc2]
        active = temp_treecover > 0
        if active.any():
            crown_top = tempvegdem
            crown_base = np.fmax(tempvegdem2, temp)  # not below the ground
            dz_overlap = np.minimum(a + halfstep, crown_top) - np.maximum(
                a - halfstep, crown_base
            )
            dL = np.clip(dz_overlap, 0.0, None) * inv_sin_alt * active
            k_lambertbeer += temp_kcoef * dL
            L_total += dL
            if debug:
                for tid in present_ids:
                    tree_pathlength_overlap[tid] += dL * (
                        temp_treecover == tid
                    )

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
        result = result + (tree_pathlength_overlap,)
    return result
