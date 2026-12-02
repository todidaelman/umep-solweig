from __future__ import division
import math

try:
    import torch
    import torch.nn.functional as F
except:
    pass
author = "xlinfr and Lemap01"


def shade_on_walls(azimuth, aspect, walls, dsm, f, shvoveg):
    # wall shadows wall parameterization
    wallbol = (walls > 0).float()

    # Removing walls in shadow due to selfshadowing
    azilow = azimuth - torch.pi / 2
    azihigh = azimuth + torch.pi / 2
    if azilow >= 0 and azihigh < 2 * torch.pi:  # 90 to 270  (SHADOW)
        facesh = (
            torch.logical_or(aspect < azilow, aspect >= azihigh).float()
            - wallbol
            + 1
        )  # TODO check
    elif azilow < 0 and azihigh <= 2 * torch.pi:  # 0 to 90
        azilow = azilow + 2 * torch.pi
        facesh = (
            torch.logical_or(aspect > azilow, aspect <= azihigh) * -1 + 1
        )  # (SHADOW)
    elif azilow > 0 and azihigh >= 2 * torch.pi:  # 270 to 360
        azihigh -= 2 * torch.pi
        facesh = (
            torch.logical_or(aspect > azilow, aspect <= azihigh) * -1 + 1
        )  # (SHADOW)

    shvo = f - dsm  # building shadow volume
    facesun = torch.logical_and(
        facesh + (walls > 0).float() == 1, walls > 0
    ).float()
    wallsun = torch.clone(walls - shvo)
    wallsun[wallsun < 0] = 0
    wallsun[facesh == 1] = 0  # Removing walls in "self"-shadow
    wallsh = torch.clone(walls - wallsun)

    wallshve = shvoveg * wallbol
    wallshve = wallshve - wallsh
    wallshve[wallshve < 0] = 0
    id = torch.where(wallshve > walls)
    wallshve[id] = walls[id].to(dtype=wallshve.dtype)
    wallsun = wallsun - wallshve  # problem with wallshve only
    id = torch.where(wallsun < 0)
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
    device,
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
    degrees = torch.pi / 180.0
    azimuth *= degrees
    altitude *= degrees

    # measure the size of the image
    sizex = a.shape[0]
    sizey = a.shape[1]

    # initialise parameters
    dx = torch.tensor(0.0, device=device)
    dy = torch.tensor(0.0, device=device)
    dz = torch.tensor(0.0, device=device)
    temp = torch.zeros((sizex, sizey), device=device)
    tempvegdem = torch.zeros((sizex, sizey), device=device)
    tempvegdem2 = torch.zeros((sizex, sizey), device=device)
    templastfabovea = torch.zeros((sizex, sizey), device=device)
    templastgabovea = torch.zeros((sizex, sizey), device=device)
    bushplant = bush > 1
    sh = torch.zeros((sizex, sizey), device=device)  # shadows from buildings
    vbshvegsh = torch.clone(sh)  # vegetation blocking buildings
    vegsh = torch.add(
        torch.zeros((sizex, sizey), device=device), bushplant
    ).to(
        torch.float64
    )  # vegetation shadow
    f = torch.clone(a)
    shvoveg = torch.clone(vegdem)  # for vegetation shadowvolume

    # other loop parameters
    pibyfour = torch.pi / 4
    threetimespibyfour = 3 * pibyfour
    fivetimespibyfour = 5 * pibyfour
    seventimespibyfour = 7 * pibyfour
    sinazimuth = torch.sin(azimuth)
    cosazimuth = torch.cos(azimuth)
    tanazimuth = torch.tan(azimuth)
    signsinazimuth = torch.sign(sinazimuth)
    signcosazimuth = torch.sign(cosazimuth)
    dssin = torch.abs(1 / sinazimuth)
    dscos = torch.abs(1 / cosazimuth)
    tanaltitudebyscale = torch.tan(altitude) / scale

    index = 0

    # new case with pergola (thin vertical layer of vegetation), August 2021
    dzprev = 0

    # main loop
    while (
        (amaxvalue >= dz)
        and (torch.abs(dx) < sizex)
        and (torch.abs(dy) < sizey)
    ):
        if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
            (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
        ):
            dy = signsinazimuth * index
            dx = (
                -1
                * signcosazimuth
                * torch.abs(torch.round(index / tanazimuth))
            )
            ds = dssin
        else:
            dy = signsinazimuth * torch.abs(torch.round(index * tanazimuth))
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
        absdx = torch.abs(dx)
        absdy = torch.abs(dy)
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

        f = torch.fmax(f, temp)  # Moving building shadow
        # moving vegetation shadow volume
        shvoveg = torch.fmax(shvoveg, tempvegdem)

        sh[f > a] = 1
        sh[f <= a] = 0
        fabovea = (tempvegdem > a).int()  # vegdem above DEM
        gabovea = (tempvegdem2 > a).int()  # vegdem2 above DEM

        # new pergola condition
        templastfabovea[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dzprev
        templastgabovea[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dzprev
        lastfabovea = templastfabovea > a
        lastgabovea = templastgabovea > a
        dzprev = dz
        vegsh2 = torch.add(
            torch.add(
                torch.add(fabovea, gabovea).to(torch.float64), lastfabovea
            ).to(torch.float64),
            lastgabovea,
        ).to(torch.float64)
        vegsh2[vegsh2 == 4] = 0.0
        # vegsh2[vegsh2 == 1] = 0. # This one is the ultimate question...
        vegsh2[vegsh2 > 0] = 1.0

        vegsh = torch.fmax(vegsh, vegsh2)
        vegsh[vegsh * sh > 0] = 0
        # removing shadows 'behind' buildings
        vbshvegsh = torch.clone(vegsh) + vbshvegsh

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
        wallsh_, wallsun_, wallshve_, facesh_, facesun_ = shade_on_walls(
            azimuth, aspect_scheme, walls_scheme, a, f, shvoveg
        )

        shade_on_wall = wallsh_.clone()
        shade_on_wall[shade_on_wall < wallshve_] = wallshve_[
            shade_on_wall < wallshve_
        ]

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()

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


def _treecover_extinction(treecover, treecover_lut, vegetation, device, dtype):
    """
    Validate the tree cover inputs and build the per-pixel extinction raster.

    vegetation : (sizex, sizey) boolean tensor, True where there is a canopy
                 above the ground

    Returns
    -------
    tree_ids : (sizex, sizey) int64 tensor, 0 where there is no tree
    kcoef    : (sizex, sizey) tensor of `dtype`, G * LAD [1/m] of the tree
               class in each pixel, 0 where there is no tree
    present  : sorted list of the tree ids that occur in the raster
    """
    if treecover_lut is None:
        raise ValueError(
            "treecover_lut must be provided when treecover is given"
        )
    treecover = torch.as_tensor(treecover, device=device)
    if tuple(treecover.shape) != tuple(vegetation.shape):
        raise ValueError(
            "treecover has shape {} but the DSM has shape {}".format(
                tuple(treecover.shape), tuple(vegetation.shape)
            )
        )

    # everything that is not a positive id (0, negative, nodata, NaN) = no tree
    tree_ids = torch.where(
        treecover > 0, treecover, torch.zeros_like(treecover)
    ).to(torch.int64)
    unclassified = vegetation & (tree_ids == 0)
    if unclassified.any():
        raise ValueError(
            "{} vegetation pixels have no tree id in treecover. With a tree "
            "cover raster, every pixel with a canopy needs a tree id "
            "> 0.".format(int(unclassified.sum().item()))
        )
    present, inverse = torch.unique(tree_ids, return_inverse=True)
    present = [int(tid) for tid in present.tolist()]

    lut = {int(key): value for key, value in treecover_lut.items()}
    missing = [tid for tid in present if tid > 0 and tid not in lut]
    if missing:
        raise ValueError(
            "treecover contains ids that are not in treecover_lut: {}".format(
                missing
            )
        )

    kcoef_present = []
    for tid in present:
        if tid <= 0:
            kcoef_present.append(0.0)
            continue
        lad = float(lut[tid]["LAD"])
        g = float(lut[tid].get("G", 0.5))
        if not (
            math.isfinite(lad) and lad >= 0.0 and math.isfinite(g) and g >= 0.0
        ):
            raise ValueError(
                "treecover_lut entry {} needs finite LAD >= 0 and G >= 0, "
                "got LAD={}, G={}".format(tid, lad, g)
            )
        kcoef_present.append(g * lad)

    kcoef = torch.tensor(kcoef_present, device=device, dtype=dtype)[inverse]
    return tree_ids, kcoef, [tid for tid in present if tid > 0]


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
    device,
    walls_scheme=False,
    aspect_scheme=False,
    *,
    treecover=None,
    treecover_lut=None,
    debug=False,
):
    """
    shadowingfunction_wallheight_23 with a per-pixel vegetation transmissivity
    from the Lambert-Beer law (transmissivity scheme 1). Torch version of
    shadowingfunction_wallheight_23_treecover in
    shadowingfunction_wallheight_23.py; see there for the method.

    The shadow casting is identical to shadowingfunction_wallheight_23: the
    first outputs are the same tensors that function returns.

    INPUTS (in addition to shadowingfunction_wallheight_23, keyword only):
    treecover = tree id raster (tensor or array), same shape as the DSM.
                Values <= 0 = no tree.
    treecover_lut = dict {tree id: {"LAD": leaf area density [m2/m3],
                                    "G": leaf projection function [-]}}
                    "G" is optional and defaults to 0.5. Every id in
                    treecover needs an entry, and every pixel with a canopy
                    needs a tree id.
    debug = if True, also return the path length per tree id and the assumed
            part of the path length.

    OUTPUT:
    Without treecover: exactly the output of shadowingfunction_wallheight_23.

    With treecover, the output of shadowingfunction_wallheight_23 followed by
    tree_transmissivity = exp(-sum(G * LAD * dL)), 1 where the pixel is not
                          in vegetation shadow (vegsh == 1)
    L_total = total slant path length through tree crowns [m], measured and
              assumed
    and, if debug is True,
    tree_pathlength_overlap = dict {tree id: path length through that id [m]}
    L_assumed = the part of L_total that was assumed, not measured [m]

    tree_transmissivity and L_total have the dtype of the DSM.

    Note: unlike shadowingfunction_wallheight_23, azimuth and altitude are
    not changed in place, so no .clone() is needed in the call.

    Todi Daelman, Ghent University, 2026
    """

    if treecover is None:
        return shadowingfunction_wallheight_23(
            a,
            vegdem,
            vegdem2,
            torch.clone(torch.as_tensor(azimuth, device=device)),
            torch.clone(torch.as_tensor(altitude, device=device)),
            scale,
            amaxvalue,
            bush,
            walls,
            aspect,
            device,
            walls_scheme,
            aspect_scheme,
        )

    # conversion
    degrees = torch.pi / 180.0
    if not torch.is_tensor(azimuth):
        azimuth = torch.tensor(
            float(azimuth), dtype=torch.float64, device=device
        )
    if not torch.is_tensor(altitude):
        altitude = torch.tensor(
            float(altitude), dtype=torch.float64, device=device
        )
    azimuth = azimuth * degrees
    altitude = altitude * degrees

    # measure the size of the image
    sizex = a.shape[0]
    sizey = a.shape[1]

    # tree cover: per-pixel extinction coefficient G * LAD
    if not (0.0 < altitude <= torch.pi / 2 + 1e-6):
        raise ValueError(
            "the sun altitude must be between 0 (excluded) and 90 degrees "
            "to calculate the tree transmissivity"
        )
    vegetation = vegdem > a
    tree_ids, kcoef, present_ids = _treecover_extinction(
        treecover, treecover_lut, vegetation, device, a.dtype
    )

    # initialise parameters
    dx = torch.tensor(0.0, device=device)
    dy = torch.tensor(0.0, device=device)
    dz = torch.tensor(0.0, device=device)
    temp = torch.zeros((sizex, sizey), device=device)
    tempvegdem = torch.zeros((sizex, sizey), device=device)
    tempvegdem2 = torch.zeros((sizex, sizey), device=device)
    templastfabovea = torch.zeros((sizex, sizey), device=device)
    templastgabovea = torch.zeros((sizex, sizey), device=device)
    bushplant = bush > 1
    sh = torch.zeros((sizex, sizey), device=device)  # shadows from buildings
    vbshvegsh = torch.clone(sh)  # vegetation blocking buildings
    vegsh = torch.add(
        torch.zeros((sizex, sizey), device=device), bushplant
    ).to(
        torch.float64
    )  # vegetation shadow
    f = torch.clone(a)
    shvoveg = torch.clone(vegdem)  # for vegetation shadowvolume

    # other loop parameters
    pibyfour = torch.pi / 4
    threetimespibyfour = 3 * pibyfour
    fivetimespibyfour = 5 * pibyfour
    seventimespibyfour = 7 * pibyfour
    sinazimuth = torch.sin(azimuth)
    cosazimuth = torch.cos(azimuth)
    tanazimuth = torch.tan(azimuth)
    signsinazimuth = torch.sign(sinazimuth)
    signcosazimuth = torch.sign(cosazimuth)
    dssin = torch.abs(1 / sinazimuth)
    dscos = torch.abs(1 / cosazimuth)
    tanaltitudebyscale = torch.tan(altitude) / scale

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
    inv_sin_alt = 1.0 / torch.sin(altitude)
    half_cell = 0.5 * torch.minimum(
        dz_step, torch.as_tensor(1.0 / scale, device=device).to(dz_step.dtype)
    )
    crown_depth = torch.where(
        vegetation, vegdem - torch.fmax(vegdem2, a), torch.zeros_like(a)
    )
    assumed_overlap = torch.where(
        crown_depth > 0,
        torch.clamp(crown_depth, max=half_cell.item()),
        half_cell.to(a.dtype),
    ).to(a.dtype)
    temp_treecover = torch.zeros(
        (sizex, sizey), device=device, dtype=torch.int64
    )
    temp_kcoef = torch.zeros((sizex, sizey), device=device, dtype=a.dtype)
    temp_assumed = torch.zeros((sizex, sizey), device=device, dtype=a.dtype)
    k_lambertbeer = torch.zeros(
        (sizex, sizey), device=device, dtype=a.dtype
    )  # optical depth sum(G*LAD*dL)
    L_total = torch.zeros(
        (sizex, sizey), device=device, dtype=a.dtype
    )  # slant path length through crowns
    if debug:
        tree_pathlength_overlap = {
            tid: torch.zeros((sizex, sizey), device=device, dtype=a.dtype)
            for tid in present_ids
        }
        L_assumed = torch.zeros(
            (sizex, sizey), device=device, dtype=a.dtype
        )  # assumed part of L_total

    # main loop
    while (
        (amaxvalue >= dz)
        and (torch.abs(dx) < sizex)
        and (torch.abs(dy) < sizey)
    ):
        if ((pibyfour <= azimuth) and (azimuth < threetimespibyfour)) or (
            (fivetimespibyfour <= azimuth) and (azimuth < seventimespibyfour)
        ):
            dy = signsinazimuth * index
            dx = (
                -1
                * signcosazimuth
                * torch.abs(torch.round(index / tanazimuth))
            )
            ds = dssin
        else:
            dy = signsinazimuth * torch.abs(torch.round(index * tanazimuth))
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
        absdx = torch.abs(dx)
        absdy = torch.abs(dy)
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

        f = torch.fmax(f, temp)  # Moving building shadow
        # moving vegetation shadow volume
        shvoveg = torch.fmax(shvoveg, tempvegdem)

        sh[f > a] = 1
        sh[f <= a] = 0
        fabovea = (tempvegdem > a).int()  # vegdem above DEM
        gabovea = (tempvegdem2 > a).int()  # vegdem2 above DEM

        # new pergola condition
        templastfabovea[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dzprev
        templastgabovea[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dzprev
        lastfabovea = templastfabovea > a
        lastgabovea = templastgabovea > a
        dz_stretch = dz - dzprev  # tree cover: climbed since the last step
        dzprev = dz
        vegsh2 = torch.add(
            torch.add(
                torch.add(fabovea, gabovea).to(torch.float64), lastfabovea
            ).to(torch.float64),
            lastgabovea,
        ).to(torch.float64)
        vegsh2[vegsh2 == 4] = 0.0
        # vegsh2[vegsh2 == 1] = 0. # This one is the ultimate question...
        vegsh2[vegsh2 > 0] = 1.0

        vegsh = torch.fmax(vegsh, vegsh2)
        vegsh[vegsh * sh > 0] = 0
        # removing shadows 'behind' buildings
        vbshvegsh = torch.clone(vegsh) + vbshvegsh

        # tree cover: path length through the column the ray is passing now,
        # over the same stretch as the vegetation shadow test above: from the
        # ray height at the previous step to the height at this step. The
        # heights are relative to the previous step (templast...).
        temp_treecover[0:sizex, 0:sizey] = 0
        temp_kcoef[0:sizex, 0:sizey] = 0.0
        temp_assumed[0:sizex, 0:sizey] = 0.0
        temp_treecover[xp1:xp2, yp1:yp2] = tree_ids[xc1:xc2, yc1:yc2]
        temp_kcoef[xp1:xp2, yp1:yp2] = kcoef[xc1:xc2, yc1:yc2]
        temp_assumed[xp1:xp2, yp1:yp2] = assumed_overlap[xc1:xc2, yc1:yc2]
        # pixels for which the shadow test found the crown of this column
        hit = (vegsh2 > 0) & (temp_treecover > 0)
        dz_overlap = torch.clamp(
            templastfabovea - a, max=float(dz_stretch)
        ) - torch.clamp(templastgabovea - a, min=0.0)
        measured = dz_overlap > 0
        # no measurable overlap: assume half of one cell
        dL = (
            torch.where(measured, dz_overlap.to(a.dtype), temp_assumed)
            * hit
            * inv_sin_alt
        ).to(a.dtype)
        k_lambertbeer += temp_kcoef * dL
        L_total += dL
        if debug:
            for tid in present_ids:
                tree_pathlength_overlap[tid] += dL * (temp_treecover == tid)
            L_assumed += dL * ~measured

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
        wallsh_, wallsun_, wallshve_, facesh_, facesun_ = shade_on_walls(
            azimuth, aspect_scheme, walls_scheme, a, f, shvoveg
        )

        shade_on_wall = wallsh_.clone()
        shade_on_wall[shade_on_wall < wallshve_] = wallshve_[
            shade_on_wall < wallshve_
        ].to(dtype=shade_on_wall.dtype)

    # tree cover: Lambert-Beer transmissivity, only inside vegetation shadow
    tree_transmissivity = torch.exp(-k_lambertbeer)
    tree_transmissivity[vegsh > 0] = 1.0

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()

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
