"""
hill_sites.py — the village/ward registry for the flash-flood system.

SIH 2026 PS 26192 asks for *hyper-local* warnings "at village or ward level".
That only means something if the system is actually anchored to named
places with real coordinates, so this file is the single source of truth
for which places the whole pipeline covers.

Each site is a real, named settlement in an Indian hill district with a
documented history of flash floods, landslides, cloudbursts or glacial
outburst flooding. Coordinates are settlement centroids (WGS84), accurate
to roughly a kilometre — the resolution the free data sources below can
honestly support. `district` is used to join the India Flood Inventory
(Saharia et al. 2021) historical flood-exposure layer.

Adding a village is a one-line change here; nothing else in the pipeline
hardcodes a site list.
"""
from typing import Dict, NamedTuple


class Site(NamedTuple):
    site_id: str
    name: str
    ward: str          # ward / tehsil / valley the settlement sits in
    district: str      # used to join district_flooded_area.csv
    state: str
    lat: float
    lon: float
    basin: str         # river / stream the settlement drains to


SITES: Dict[str, Site] = {s.site_id: s for s in [
    # ---- Uttarakhand (Alaknanda / Bhagirathi / Kali basins) -------------
    Site("UK_KEDARNATH", "Kedarnath", "Ukhimath", "Rudraprayag", "Uttarakhand", 30.735, 79.067, "Mandakini"),
    Site("UK_JOSHIMATH", "Joshimath", "Joshimath", "Chamoli", "Uttarakhand", 30.555, 79.564, "Alaknanda"),
    Site("UK_THARALI", "Tharali", "Tharali", "Chamoli", "Uttarakhand", 30.050, 79.530, "Pindar"),
    Site("UK_UTTARKASHI", "Uttarkashi", "Bhatwari", "Uttarkashi", "Uttarakhand", 30.730, 78.440, "Bhagirathi"),
    Site("UK_MUNSIYARI", "Munsiyari", "Munsiyari", "Pithoragarh", "Uttarakhand", 30.067, 80.239, "Goriganga"),
    Site("UK_DHARCHULA", "Dharchula", "Dharchula", "Pithoragarh", "Uttarakhand", 29.850, 80.530, "Kali"),
    Site("UK_NAINITAL", "Nainital", "Nainital", "Nainital", "Uttarakhand", 29.380, 79.450, "Balia Nala"),

    # ---- Himachal Pradesh (Beas / Sutlej / Ravi basins) ----------------
    Site("HP_MANALI", "Manali", "Manali", "Kullu", "Himachal Pradesh", 32.240, 77.190, "Beas"),
    Site("HP_KULLU", "Kullu", "Kullu", "Kullu", "Himachal Pradesh", 31.960, 77.110, "Beas"),
    Site("HP_MANDI", "Mandi", "Sadar", "Mandi", "Himachal Pradesh", 31.710, 76.930, "Beas"),
    Site("HP_RECKONGPEO", "Reckong Peo", "Kalpa", "Kinnaur", "Himachal Pradesh", 31.540, 78.270, "Sutlej"),
    Site("HP_DHARAMSHALA", "Dharamshala", "Dharamshala", "Kangra", "Himachal Pradesh", 32.220, 76.320, "Manjhi"),
    Site("HP_CHAMBA", "Chamba", "Chamba", "Chamba", "Himachal Pradesh", 32.560, 76.130, "Ravi"),
    Site("HP_SHIMLA", "Shimla", "Shimla Urban", "Shimla", "Himachal Pradesh", 31.100, 77.170, "Sutlej"),

    # ---- Jammu & Kashmir / Ladakh (Chenab / Indus basins) --------------
    Site("JK_KISHTWAR", "Kishtwar", "Kishtwar", "Kishtwar", "Jammu & Kashmir", 33.310, 75.770, "Chenab"),
    Site("JK_RAMBAN", "Ramban", "Ramban", "Ramban", "Jammu & Kashmir", 33.240, 75.240, "Chenab"),
    Site("JK_POONCH", "Poonch", "Haveli", "Poonch", "Jammu & Kashmir", 33.770, 74.090, "Poonch"),
    Site("LA_LEH", "Leh", "Leh", "Leh", "Ladakh", 34.160, 77.580, "Indus"),

    # ---- Sikkim (Teesta basin) -----------------------------------------
    Site("SK_LACHEN", "Lachen", "Lachen", "Mangan", "Sikkim", 27.720, 88.550, "Teesta"),
    Site("SK_CHUNGTHANG", "Chungthang", "Chungthang", "Mangan", "Sikkim", 27.600, 88.650, "Teesta"),
    Site("SK_SINGTAM", "Singtam", "Singtam", "Gangtok", "Sikkim", 27.230, 88.500, "Teesta"),
    Site("SK_GANGTOK", "Gangtok", "Gangtok Urban", "Gangtok", "Sikkim", 27.330, 88.610, "Ranikhola"),

    # ---- North-East hill states ----------------------------------------
    Site("AR_TAWANG", "Tawang", "Tawang", "Tawang", "Arunachal Pradesh", 27.590, 91.870, "Tawang Chu"),
    Site("AR_ITANAGAR", "Itanagar", "Itanagar Capital", "Papum Pare", "Arunachal Pradesh", 27.080, 93.610, "Dikrong"),
    Site("ML_SOHRA", "Sohra (Cherrapunji)", "Sohra", "East Khasi Hills", "Meghalaya", 25.270, 91.730, "Umiew"),
    Site("MZ_AIZAWL", "Aizawl", "Aizawl Urban", "Aizawl", "Mizoram", 23.730, 92.720, "Tlawng"),
]}

SITE_IDS = list(SITES.keys())


def get_site(site_id: str) -> Site:
    """Case-insensitive lookup by site_id or by settlement name."""
    key = site_id.strip().upper().replace(" ", "_")
    if key in SITES:
        return SITES[key]
    for site in SITES.values():
        if site.name.upper() == site_id.strip().upper():
            return site
    raise KeyError(site_id)
