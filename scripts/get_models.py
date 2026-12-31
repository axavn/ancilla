"""Downloads the detailed 3D models that the Blender film uses, about 190 MB, into models/ (not in git).

The simulation doesn't need them. Who made them, and what their licences ask for, is written to models/CREDITS.md.
"""

import io
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TO = Path(__file__).resolve().parents[1] / "models"
SCANS = [
    "Lenovo_Yoga_2_11",
    "HP_1800_Tablet_8GB_7",
    "Nikon_1_AW1_w11275mm_Lens_Silver",
    "Hefty_Waste_Basket_Decorative_Bronze_85_liter",
    "Curver_Storage_Bin_Black_Small",
    "Rubbermaid_Large_Drainer",
    "Room_Essentials_Dish_Drainer_Collapsible_White",
    "BIA_Cordon_Bleu_White_Porcelain_Utensil_Holder_900028",
    "Markings_Desk_Caddy",
    "Poppin_File_Sorter_White",
    "Razer_Abyssus_Ambidextrous_Gaming_Mouse",
    "Now_Designs_Bowl_Akita_Black",
    "Threshold_Bistro_Ceramic_Dinner_Plate_Ruby_Ring",
    "BIA_Porcelain_Ramekin_With_Glazed_Rim_35_45_oz_cup",
    "ACE_Coffee_Mug_Kristen_16_oz_cup",
    "Cole_Hardware_Mug_Classic_Blue",
    "Mastic_Gum",
    "LTyrosine",
    "Cole_Hardware_Bowl_Scirocco_YellowBlue",
    "Perricone_MD_No_Lipstick_Lipstick",
    "Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book",
    "SNAIL_MEASURING_TAPE",
    "Threshold_Tray_Rectangle_Porcelain",
]
POLY_HAVEN = [
    "food_apple_01",
    "measuring_tape_01",
    "round_spectacles",
    "stationery_supplies",
    "vintage_stapler",
    "binder_notebook",
    "desk_lamp_arm_01",
    "metal_trash_can",
    "office_notepads",
    "plastic_crate_02",
    "plastic_container",
]
OBJAVERSE = {
    "calculator_casio": ("000-147", "74da8c63b95642a69f6807b9b467766b", "Amine.Elouneg"),
    "calculator_classwiz": ("000-156", "22ac8280c1434e5f8b41e2fdec45abd6", "Niilo Poutanen"),
    "cutlery": ("000-149", "8f59435c14c74e9dbe82a4c488882df9", "Okayest"),
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "model-download"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return reply.read()


def scan(name: str) -> str:
    folder = TO / name
    if not folder.exists():
        with zipfile.ZipFile(
            io.BytesIO(fetch(f"https://fuel.gazebosim.org/1.0/GoogleResearch/models/{name}.zip"))
        ) as z:
            z.extractall(folder)
    return f"- {name}: Google Research (Google Scanned Objects), CC BY 4.0"


def poly_haven(name: str) -> str:
    folder = TO / name
    if not folder.exists():
        files = json.loads(fetch(f"https://api.polyhaven.com/files/{name}"))["gltf"]["1k"]["gltf"]
        for path, url in [
            (f"{name}.gltf", files["url"]),
            *((k, v["url"]) for k, v in files["include"].items()),
        ]:
            to = (folder / path).resolve()
            if not to.is_relative_to(folder.resolve()):
                raise ValueError(f"{path} would land outside its folder")
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(fetch(url))
    return f"- {name}: Poly Haven, CC0"


def objaverse(name: str) -> str:
    part, uid, maker = OBJAVERSE[name]
    to = TO / name / f"{name}.glb"
    if not to.exists():
        data = fetch(f"https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/{part}/{uid}.glb")
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(data)
    return f"- {name}: {maker}, https://sketchfab.com/3d-models/{uid} (through Objaverse), CC BY 4.0"


if __name__ == "__main__":
    TO.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as at_once:
        lines = [
            *at_once.map(scan, SCANS),
            *at_once.map(poly_haven, POLY_HAVEN),
            *at_once.map(objaverse, OBJAVERSE),
        ]
    (TO / "CREDITS.md").write_text("# Who made these models\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(len(lines), "models in", TO)
