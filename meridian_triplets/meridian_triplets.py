from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter


STAGE1 = [
    (1, "Accra, Ghana"),
    (2, "Algiers, Algeria"),
    (3, "Ankara, Turkey"),
    (4, "Arles, France"),
    (5, "Buffalo, New York, USA"),
    (6, "Cairo, Egypt"),
    (7, "Casablanca, Morocco"),
    (8, "Copenhagen, Denmark"),
    (9, "DeKalb, Illinois, USA"),
    (10, "Dimtu, Ethiopia"),
    (11, "Divo, Ivory Coast"),
    (12, "Eyjafjallajökull, Iceland"),
    (13, "Georgetown, Ascension Island"),
    (14, "Heard Island"),
    (15, "Île de la Possession, French Southern and Antarctic Lands"),
    (16, "Iturup Island"),
    (17, "Kabul, Afghanistan"),
    (18, "Kupang, Indonesia"),
    (19, "Lahore, Pakistan"),
    (20, "Lima, Peru"),
    (21, "Maputo, Mozambique"),
    (22, "Montreal, Quebec, Canada"),
    (23, "Moscow, Russia"),
    (24, "Nazaré, Portugal"),
    (25, "New Orleans, Louisiana, USA"),
    (26, "Nome, Alaska, USA"),
    (27, "Queensland, Australia"),
    (28, "Seoul, South Korea"),
    (29, "Tampa, Florida, USA"),
    (30, "Tallinn, Estonia"),
    (31, "Tashkent, Uzbekistan"),
    (32, "Thane, India"),
    (33, "Tierra del Fuego, Argentina"),
    (34, "Tijuana, Mexico"),
    (35, "Lower Hutt, New Zealand"),
    (36, "Wichita, Kansas, USA"),
    (37, "Yellowknife, Northwest Territories, Canada"),
    (38, "Yellowstone National Park, USA"),
    (39, "Sucre, Bolivia"),
    (40, "Kandi, Benin"),
    (41, "North York, Ontario, Canada"),
    (42, "Tbilisi, Georgia"),
    (43, "Toad Suck, Arkansas, USA"),
    (44, "X – (SWosswalk)"),
    (45, "X – (Sudoku)"),
    (46, "Doha, Qatar"),
    (47, "Malé, Maldives"),
    (48, "Antananarivo, Madagascar"),
    (49, "Gaborone, Botswana"),
    (50, "Quito, Ecuador"),
    (51, "South Pole"),
]

STAGE2 = [
    (1, "Casper, Wyoming, USA"),
    (2, "Arzamas, Russia"),
    (3, "Mubi, Nigeria"),
    (4, "Baku, Azerbaijan"),
    (5, "Moora, Western Australia, Australia"),
    (6, "Surat, Gujarat, India"),
    (7, "Marquette, Michigan, USA"),
    (8, "Beatty, Nevada, USA"),
    (9, "Mosul, Iraq"),
    (10, "Visby, Sweden"),
    (11, "Istanbul, Turkey"),
    (12, "Genoa, Italy"),
    (13, "Mayotte"),
    (14, "Giresun, Turkey"),
    (15, "L'Ascension, Quebec, Canada"),
    (16, "Okato, New Zealand"),
    (17, "Nova Russas, Brazil"),
    (18, "České Budějovice, Czechia"),
    (19, "Christchurch, New Zealand"),
    (20, "Castelo Branco, Portugal"),
    (21, "Curicó, Chile"),
    (22, "Sokodé, Togo"),
    (23, "Monkey Bay, Malawi"),
    (24, "Antalya, Turkey"),
    (25, "Ambanja, Madagascar"),
    (26, "Saint-Pierre, Saint Pierre and Miquelon"),
    (27, "Krasnodar, Russia"),
    (28, "José de San Martín, Argentina"),
    (29, "Derby, Western Australia, Australia"),
    (30, "Manaus, Brazil"),
    (31, "Pune, Maharashtra, India"),
    (32, "Hasik, Oman"),
    (33, "Velingrad, Bulgaria"),
    (34, "Marrakesh, Morocco"),
    (35, "Orlando, Florida, USA"),
    (36, "Charlotte, North Carolina, USA"),
    (37, "Edmonton, Alberta, Canada"),
    (38, "Vladivostok, Russia"),
    (39, "Cochabamba, Bolivia"),
    (40, "Tacurong, Philippines"),
]


# ----------------------------
# Vector math on the unit sphere
# ----------------------------

def deg2rad(x: float) -> float:
    return x * math.pi / 180.0

def unit_xyz(lat_deg: float, lon_deg: float) -> Tuple[float, float, float]:
    lat = deg2rad(lat_deg)
    lon = deg2rad(lon_deg)
    clat = math.cos(lat)
    return (clat * math.cos(lon), clat * math.sin(lon), math.sin(lat))

def cross(a, b):
    ax, ay, az = a
    bx, by, bz = b
    return (ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(a):
    return math.sqrt(dot(a, a))

def angle_from_plane(normal, p) -> float:
    """
    Angular distance (radians) of point p from the plane through origin with given normal.
    If normal is unit, then |dot(normal, p)| = sin(angle).
    """
    nrm = norm(normal)
    if nrm == 0:
        return math.pi
    val = abs(dot(normal, p)) / nrm  # equals sin(theta)
    val = max(0.0, min(1.0, val))
    return math.asin(val)

Z_AXIS = (0.0, 0.0, 1.0)

@dataclass(frozen=True)
class Loc:
    stage: int
    id: int
    name: str
    lat: float
    lon: float
    xyz: Tuple[float, float, float]

def great_circle_through_poles_triplets(
    s1: List[Loc],
    s2: List[Loc],
    tol_deg: float,
) -> List[Tuple[Loc, Loc, Loc, float]]:
    """
    For each pair (A,B) from stage1 define great-circle plane normal n = A×B.
    Condition 1: plane contains Z-axis => n·Z ≈ 0  (i.e., |n_z| small)
    Condition 2: C lies in same plane => n·C ≈ 0
    Use angular tolerances relative to plane.
    Score = max(angle(Z-axis from plane), angle(C from plane), angle(A from plane)=0, angle(B from plane)=0)
    """
    tol = deg2rad(tol_deg)
    out = []
    n1 = len(s1)

    for i in range(n1):
        for j in range(i+1, n1):
            A = s1[i]
            B = s1[j]
            n = cross(A.xyz, B.xyz)
            if norm(n) == 0:
                continue

            # angle of Z-axis from plane = angle between Z and plane = asin(|n·Z|/|n|)
            angZ = angle_from_plane(n, Z_AXIS)
            if angZ > tol:
                continue

            for C in s2:
                angC = angle_from_plane(n, C.xyz)
                if angC <= tol:
                    score = max(angZ, angC)
                    out.append((A, B, C, score))

    out.sort(key=lambda t: (t[3], t[2].id, t[0].id, t[1].id))
    return out

def greedy_one_per_stage2(trips):
    used = set()
    chosen = []
    for a,b,c,sc in trips:
        if c.id in used:
            continue
        used.add(c.id)
        chosen.append((a,b,c,sc))
    return chosen


# ----------------------------
# Geocoding
# ----------------------------

def geocode_list(stage: int, items, geocode_fn):
    locs = []
    for _id, name in items:
        if stage == 1 and _id in (44, 45):
            continue

        # Exclude South Pole by default; it creates degeneracy in pair selection.
        if stage == 1 and _id == 51:
            continue

        res = geocode_fn(name)
        if not res:
            print(f"GEOCODE FAILED: Stage {stage} #{_id} {name}")
            continue
        lat, lon = float(res.latitude), float(res.longitude)
        locs.append(Loc(stage, _id, name, lat, lon, unit_xyz(lat, lon)))
    return locs

def main():
    geolocator = Nominatim(user_agent="polar-greatcircle-triplets")
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.0, swallow_exceptions=True)

    print("Geocoding Stage 1...")
    s1 = geocode_list(1, STAGE1, geocode)
    print(f"Stage1 geocoded: {len(s1)}")

    print("Geocoding Stage 2...")
    s2 = geocode_list(2, STAGE2, geocode)
    print(f"Stage2 geocoded: {len(s2)}")

    for tol in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0]:
        trips = great_circle_through_poles_triplets(s1, s2, tol_deg=tol)
        chosen = greedy_one_per_stage2(trips)

        print("\n" + "="*70)
        print(f"Tolerance: ±{tol:.2f}° (angular distance from plane)")
        print(f"Triplets found: {len(trips)}")
        print(f"Stage2 covered (one each): {len(chosen)} / {len(s2)}")

        if len(chosen) >= 35:
            print("\nSelected triplets (Stage2 used once):")
            for a,b,c,sc in chosen:
                print(f"S2[{c.id:02d}] {c.name:35s}  |  "
                      f"S1[{a.id:02d}] {a.name:25.25s} + S1[{b.id:02d}] {b.name:25.25s}  "
                      f"score={sc*180/math.pi:.3f}°")
            break

if __name__ == "__main__":
    main()

