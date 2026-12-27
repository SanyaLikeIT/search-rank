"""Original micro-catalog with deliberately incomplete judgments."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .common import atomic
from .download import PREFIX


def fixture(root: Path) -> None:
    products = []
    examples = []
    cases = [
        ("Nova X100", "Nova X100 camera", "Nova X200 camera", "Nova X100 protective case"),
        ("red headphones", "red headphones", "crimson earphones", "red headphones stand"),
        ("wireless mouse", "wireless mouse", "wired mouse", "wireless mouse pad"),
        ("green mug", "green mug", "teal cup", "green mug lid"),
        ("USB-C 65W", "USB-C 65W charger", "USB-C 45W charger", "USB-C 65W cable"),
        ("shoes", "walking shoes", "boots", "shoes brush"),
        ("lamp", "desk lamp", "lantern", "lamp shade"),
        ("backpack", "daypack", "satchel", "backpack cover"),
        ("batteries", "AA batteries", "AAA batteries", "batteries box"),
        ("coffee maker", "coffee maker", "espresso machine", "coffee maker filter"),
        ("bike", "road bicycle", "mountain bike", "bike repair kit"),
        ("kettle", "tea kettle", "water heater", "kettle cord"),
        ("blue bags", "blue bags", "navy tote", "bags strap"),
        ("clock", "wall clock", "watch", "clock battery"),
        ("laptop", "laptop", "tablet", "laptop stand"),
        ("white pens", "white pens", "pencils", "pens case"),
        ("camera", "digital camera", "film camera", "camera lens"),
        ("charger", "charger", "adapter", "charger cable"),
        ("sneakers", "running shoes", "sneakers style socks", "sneakers cleaner"),
        ("qzxunknown", "identical item", "identical item", "other"),
    ]
    for i, (query, *titles) in enumerate(cases):
        for j, title in enumerate([*titles, "plain spoon"]):
            pid = f"F{i:02}{j}"
            products.append(
                dict(
                    product_id=pid,
                    product_locale="us",
                    product_title=title,
                    product_brand="Nova" if i == 0 else None,
                    product_color="red" if "red" in title else None,
                    product_bullet_point="<b>Compact</b>" if j == 0 else None,
                )
            )
            examples.append(
                dict(
                    query_id=i,
                    query=query,
                    product_id=pid,
                    product_locale="us",
                    small_version=1,
                    split="test" if i in (0, 1, 4, 18, 19) else "train",
                    esci_label=("IIII" if i == 19 else "ESCI")[j],
                )
            )
    for key, rows in [("products", products[::-1]), ("examples", examples)]:
        with atomic(root / (PREFIX + key + ".parquet")) as f:
            pq.write_table(pa.Table.from_pylist(rows), f)
