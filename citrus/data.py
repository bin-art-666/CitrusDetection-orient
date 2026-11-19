"""Safe import, official split conversion, grouped validation and non-overlap tiling."""
from __future__ import annotations

import collections
import math
import os
import random
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from .common import NAMES, digest, label_path, path, read_json, read_labels, split_images, write_csv, write_json, write_labels


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            member = info.filename.replace("\\", "/")
            target = (destination / member).resolve()
            if not target.is_relative_to(destination) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe archive member: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as source, target.open("xb") as out:
                    shutil.copyfileobj(source, out)


def import_data(source, destination):
    source, destination = path(source), path(destination)
    if not source.exists():
        raise FileNotFoundError(source)
    if destination == source or destination.is_relative_to(source):
        raise ValueError("Destination must not equal or be inside the source")
    if destination.exists():
        raise FileExistsError(f"Will not overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".citdet-import-", dir=destination.parent))
    try:
        if source.is_dir():
            shutil.copytree(source, stage, dirs_exist_ok=True)
        else:
            safe_extract(source, stage)
        # Official outer archive contains train/test ZIPs; two levels are sufficient.
        for _ in range(2):
            archives = list(stage.rglob("*.zip"))
            if not archives:
                break
            for archive in archives:
                folder = archive.parent / archive.stem
                if folder.exists():
                    raise FileExistsError(folder)
                safe_extract(archive, folder)
                archive.unlink()  # only this newly imported temporary copy
        discover_annotations(stage)
        stage.rename(destination)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Imported raw data: {destination}")


def discover_annotations(raw):
    result = {}
    for filename in sorted(Path(raw).rglob("*.json")):
        d = read_json(filename)
        if not isinstance(d, dict) or not {"images", "annotations", "categories"} <= d.keys():
            continue
        words = re.split(r"[^a-z]+", str(filename.relative_to(raw)).lower())
        split = "train" if "train" in words else "test" if "test" in words else None
        if split is None:
            raise ValueError(f"Cannot infer official split: {filename}")
        if split in result:
            raise ValueError(f"Multiple {split} COCO files: {filename} and {result[split]}")
        result[split] = filename
    if set(result) != {"train", "test"}:
        raise ValueError("Raw data must contain separate train/test COCO JSON files")
    return result


def tree_id(name):
    stem = Path(name).stem
    for pattern in (r"^(.*?)_Fruit-", r"^(.*?)_Tree(?:Front|Back)"):
        match = re.match(pattern, stem, re.IGNORECASE)
        if match:
            return match.group(1)
    raise ValueError(f"Unknown tree naming format {name}; supply --groups JSON {{filename: tree_id}}")


def grouped_holdout(records, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1")
    groups = collections.defaultdict(list)
    for record in records:
        groups[record["tree_id"]].append(record["key"])
    if len(groups) < 2:
        raise ValueError("At least two tree groups are needed for validation")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    selected, count, target = set(), 0, len(records)*fraction
    for key in keys[:-1]:
        if not selected or abs(count+len(groups[key])-target) <= abs(count-target):
            selected.update(groups[key])
            count += len(groups[key])
    return selected


def coco_records(filename, groups=None):
    from PIL import Image
    d = read_json(filename)
    mapping = {}
    for category in d["categories"]:
        name = re.sub(r"[^a-z]", "", category["name"].lower())
        if name in {"fruitontree", "fruitontrees", "fruitontreecitrus"}:
            mapping[category["id"]] = 0
        elif name in {"fruitonground", "fruitongroundcitrus"}:
            mapping[category["id"]] = 1
    if set(mapping.values()) != {0, 1}:
        raise ValueError(f"Cannot identify both CitDet categories: {d['categories']}")
    image_index = {}
    for image in filename.parent.rglob("*"):
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            image_index.setdefault(image.name, []).append(image)
    annotations = collections.defaultdict(list)
    seen_ids = set()
    for annotation in d["annotations"]:
        if annotation["id"] in seen_ids:
            raise ValueError(f"Duplicate annotation id in {filename}")
        seen_ids.add(annotation["id"])
        if annotation["category_id"] not in mapping or annotation.get("iscrowd", 0):
            raise ValueError(f"Unsupported category/crowd annotation: {annotation['id']}")
        annotations[annotation["image_id"]].append(annotation)
    records, cleaning, image_ids = [], collections.Counter(), set()
    for image in d["images"]:
        if image["id"] in image_ids:
            raise ValueError(f"Duplicate image id in {filename}")
        image_ids.add(image["id"])
        name = Path(image["file_name"].replace("\\", "/")).name
        candidates = image_index.get(name, [])
        if len(candidates) != 1:
            raise ValueError(f"Missing/ambiguous image {name}: {candidates}")
        source = candidates[0]
        with Image.open(source) as pil:
            width, height = pil.size
            if (width, height) != (image["width"], image["height"]):
                raise ValueError(f"Image/annotation dimensions differ: {source}")
            if pil.getexif().get(274, 1) != 1:
                raise ValueError(f"EXIF orientation must be normalized with annotations: {source}")
        boxes, seen = [], set()
        for annotation in annotations[image["id"]]:
            x, y, w, h = map(float, annotation["bbox"])
            if not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
                raise ValueError(f"Invalid box {annotation['id']} in {filename}")
            box = (mapping[annotation["category_id"]], max(0., x), max(0., y), min(float(width), x+w), min(float(height), y+h))
            if box[3] <= box[1] or box[4] <= box[2]:
                cleaning["outside_dropped"] += 1
                continue
            if box[1:] != (x, y, x+w, y+h):
                cleaning["clipped"] += 1
            if box in seen:
                cleaning["duplicates_dropped"] += 1
                continue
            seen.add(box)
            boxes.append(box)
        group = groups[name] if groups is not None else tree_id(name)
        records.append(dict(key=name, source=str(source), width=width, height=height,
                            tree_id=group, boxes=boxes, raw_boxes=len(annotations[image["id"]])))
    if set(annotations) - image_ids:
        raise ValueError(f"Orphan annotations in {filename}")
    if len({r["key"].lower() for r in records}) != len(records):
        raise ValueError("Duplicate image filename")
    return records, dict(cleaning), d


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def write_data_yaml(filename, root):
    import yaml
    Path(filename).write_text(yaml.safe_dump(dict(path=Path(root).as_posix(), train="images/train", val="images/val",
                                                test="images/test", names=NAMES), sort_keys=False), encoding="utf-8")


def prepare(raw, destination, val_fraction=.2, seed=42, groups_file=None):
    raw, destination = path(raw), path(destination)
    if destination.exists():
        raise FileExistsError(f"Use a new output directory: {destination}")
    annotations = discover_annotations(raw)
    groups = read_json(path(groups_file)) if groups_file else None
    train, train_clean, train_coco = coco_records(annotations["train"], groups)
    test, test_clean, test_coco = coco_records(annotations["test"], groups)
    if {r["key"].lower() for r in train} & {r["key"].lower() for r in test}:
        raise ValueError("Official train/test filenames overlap")
    train_hashes = {digest(r["source"]) for r in train}
    if train_hashes & {digest(r["source"]) for r in test}:
        raise ValueError("Identical image bytes across official train/test")
    validation = grouped_holdout(train, val_fraction, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".citdet-prepare-", dir=destination.parent))
    manifest = []
    try:
        for official, records in (("train", train), ("test", test)):
            for r in records:
                split = "test" if official == "test" else "val" if r["key"] in validation else "train"
                output = stage / "images" / split / r["key"]
                output.parent.mkdir(parents=True, exist_ok=True)
                link_or_copy(r["source"], output)
                write_labels(stage / "labels" / split / Path(r["key"]).with_suffix(".txt"), r["boxes"], r["width"], r["height"])
                manifest.append({k: v for k, v in r.items() if k not in {"source", "boxes"}} | dict(
                    split=split, official_split=official, image=f"images/{split}/{r['key']}",
                    boxes=len(r["boxes"]), sha256=digest(r["source"]),
                    label_sha256=digest(stage / "labels" / split / Path(r["key"]).with_suffix(".txt"))))
        for split in ("train", "val", "test"):
            (stage / "images" / split).mkdir(parents=True, exist_ok=True)
            (stage / "labels" / split).mkdir(parents=True, exist_ok=True)
        overlap = sorted({r["tree_id"] for r in train} & {r["tree_id"] for r in test})
        write_json(stage / "manifest.json", dict(schema=1, unit="original_image", seed=seed, val_fraction=val_fraction,
                   annotation_sha256={s: digest(p) for s, p in annotations.items()},
                   cleaning={"train": train_clean, "test": test_clean},
                   official_tree_overlap=overlap, images=manifest))
        raw_stats = []
        for split, coco in (("Train", train_coco), ("Test", test_coco)):
            counts = collections.Counter(a["category_id"] for a in coco["annotations"])
            category_names = {c["id"]: c["name"] for c in coco["categories"]}
            raw_stats.append(dict(split=split, images=len(coco["images"]), boxes=len(coco["annotations"]),
                                  tree=sum(n for c, n in counts.items() if "tree" in category_names[c].lower()),
                                  ground=sum(n for c, n in counts.items() if "ground" in category_names[c].lower()),
                                  average_instances=len(coco["annotations"])/len(coco["images"])))
        total = {k: sum(r[k] for r in raw_stats) for k in ("images", "boxes", "tree", "ground")}
        raw_stats.append(dict(split="All", **total, average_instances=total["boxes"]/total["images"]))
        write_csv(stage / "official_statistics.csv", raw_stats)
        write_data_yaml(stage / "dataset.yaml", destination)
        stage.rename(destination)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Prepared {len(train)} official train / {len(test)} test; validation={len(validation)}")
    if overlap:
        print(f"NOTE: official split already shares {len(overlap)} tree IDs; preserved and recorded")
    return destination


def grid_windows(width, height, grid=3, overlap=0.):
    if grid < 1 or not 0 <= overlap < 1 or width < grid or height < grid:
        raise ValueError("Invalid image/grid/overlap")
    if not overlap:
        xs = [round(i*width/grid) for i in range(grid+1)]
        ys = [round(i*height/grid) for i in range(grid+1)]
        return [(xs[c], ys[r], xs[c+1], ys[r+1]) for r in range(grid) for c in range(grid)]
    tw, th = math.ceil(width/(grid-(grid-1)*overlap)), math.ceil(height/(grid-(grid-1)*overlap))
    xs = [round(i*(width-tw)/max(grid-1, 1)) for i in range(grid)]
    ys = [round(i*(height-th)/max(grid-1, 1)) for i in range(grid)]
    return [(x, y, min(x+tw, width), min(y+th, height)) for y in ys for x in xs]


def clip_boxes(boxes, window):
    left, top, right, bottom = window
    result = []
    for cls, x1, y1, x2, y2 in boxes:
        a, b, c, d = max(x1, left), max(y1, top), min(x2, right), min(y2, bottom)
        # Normalized TXT round-trip can create sub-micropixel slivers at exact grid edges.
        # These are numerical zeros, not meaningful annotated object fragments.
        if c-a > 1e-5 and d-b > 1e-5:
            result.append([cls, a-left, b-top, c-left, d-top])
    return result


def tile_dataset(data_file, destination, grid=3):
    from PIL import Image
    from .common import dataset_root
    root, destination = dataset_root(data_file), path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    manifest = read_json(root / "manifest.json")
    if manifest["unit"] != "original_image":
        raise ValueError("Tile original images only")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".citdet-tile-", dir=destination.parent))
    records = []
    try:
        for index, original in enumerate(manifest["images"]):
            source = root / original["image"]
            split = original["split"]
            with Image.open(source) as image:
                boxes = read_labels(label_path(source), *image.size)
                for tile_index, window in enumerate(grid_windows(*image.size, grid)):
                    name = f"{source.stem}__tile{tile_index:02}.jpg"
                    relative = f"images/{split}/{name}"
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    image.crop(window).convert("RGB").save(target, quality=95)
                    tw, th = window[2]-window[0], window[3]-window[1]
                    clipped = clip_boxes(boxes, window)
                    write_labels(stage / "labels" / split / Path(name).with_suffix(".txt"), clipped, tw, th)
                    records.append(dict(key=name, image=relative, split=split, official_split=original["official_split"],
                                        tree_id=original["tree_id"], parent=original["key"], window=window,
                                        width=tw, height=th, boxes=len(clipped), sha256=digest(target),
                                        label_sha256=digest(stage / "labels" / split / Path(name).with_suffix(".txt"))))
            if (index+1) % 50 == 0:
                print(f"Tiled {index+1}/{len(manifest['images'])} originals", flush=True)
        write_json(stage / "manifest.json", dict(schema=1, unit="tile", grid=grid, overlap=0,
                   original_root=str(root), original_manifest_sha256=digest(root / "manifest.json"),
                   official_tree_overlap=manifest.get("official_tree_overlap", []), images=records))
        write_data_yaml(stage / "dataset.yaml", destination)
        stage.rename(destination)
    except BaseException:
        shutil.rmtree(stage)
        raise
    print(f"Created {len(records)} tiles: {destination}")


def dataset_stats(data_file, output, samples=6):
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .common import dataset_root
    root, output = dataset_root(data_file), path(output)
    manifest = read_json(root / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    rows, areas, counts = [], [], collections.Counter()
    for split in ("train", "val", "test"):
        images = split_images(data_file, split)
        class_counts = collections.Counter()
        for index, filename in enumerate(images):
            with Image.open(filename) as image:
                boxes = read_labels(label_path(filename), *image.size)
                class_counts.update(b[0] for b in boxes)
                areas.extend((b[3]-b[1])*(b[4]-b[2])/image.width/image.height for b in boxes)
                if index < samples:
                    draw = ImageDraw.Draw(image)
                    for cls, *box in boxes:
                        color = "magenta" if cls == 0 else "yellow"
                        draw.rectangle(box, outline=color, width=3)
                        draw.text((box[0], box[1]), "Tree" if cls == 0 else "Ground", fill=color)
                    image.thumbnail((1000, 1000))
                    image.convert("RGB").save(output / f"{split}_{index:02}.jpg")
        counts.update(class_counts)
        rows.append(dict(split=split, images=len(images), boxes=sum(class_counts.values()),
                         tree=class_counts[0], ground=class_counts[1], average_instances=sum(class_counts.values())/len(images)))
    rows.append(dict(split="all", images=sum(r["images"] for r in rows), boxes=sum(counts.values()),
                     tree=counts[0], ground=counts[1], average_instances=sum(counts.values())/sum(r["images"] for r in rows)))
    write_csv(output / "statistics.csv", rows)
    write_json(output / "statistics.json", dict(unit=manifest["unit"], rows=rows,
               annotation_cleaning=manifest.get("cleaning"), official_tree_overlap=manifest.get("official_tree_overlap", [])))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(["Tree", "Ground"], [counts[0], counts[1]], color=["purple", "gold"])
    ax[0].set_title("Class instances")
    ax[1].hist(areas, bins=40)
    ax[1].set_xlabel("Box area / image area")
    fig.tight_layout()
    fig.savefig(output / "distribution.png", dpi=160)
    plt.close(fig)
    print(f"Statistics and label previews: {output}")
