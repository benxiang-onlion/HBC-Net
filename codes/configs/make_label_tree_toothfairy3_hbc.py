from pathlib import Path
import json
import yaml


OUT_YAML = Path("/code/hbcnet/codes/configs/label_tree_toothfairy3_hbc.yaml")
OUT_MAP = Path("/code/hbcnet/codes/configs/toothfairy3_label_remap.json")


# Original ToothFairy3 labels.
# We will remap them to contiguous labels 0..77 for nnU-Net/HBC compatibility.
RAW_LABELS = [
    (1, "Lower Jawbone"),
    (2, "Upper Jawbone"),
    (3, "Left Inferior Alveolar Canal"),
    (4, "Right Inferior Alveolar Canal"),
    (5, "Left Maxillary Sinus"),
    (6, "Right Maxillary Sinus"),
    (7, "Pharynx"),
    (8, "Bridge"),
    (9, "Crown"),
    (10, "Implant"),

    (11, "Upper Right Central Incisor"),
    (12, "Upper Right Lateral Incisor"),
    (13, "Upper Right Canine"),
    (14, "Upper Right First Premolar"),
    (15, "Upper Right Second Premolar"),
    (16, "Upper Right First Molar"),
    (17, "Upper Right Second Molar"),
    (18, "Upper Right Third Molar Wisdom Tooth"),

    (21, "Upper Left Central Incisor"),
    (22, "Upper Left Lateral Incisor"),
    (23, "Upper Left Canine"),
    (24, "Upper Left First Premolar"),
    (25, "Upper Left Second Premolar"),
    (26, "Upper Left First Molar"),
    (27, "Upper Left Second Molar"),
    (28, "Upper Left Third Molar Wisdom Tooth"),

    (31, "Lower Left Central Incisor"),
    (32, "Lower Left Lateral Incisor"),
    (33, "Lower Left Canine"),
    (34, "Lower Left First Premolar"),
    (35, "Lower Left Second Premolar"),
    (36, "Lower Left First Molar"),
    (37, "Lower Left Second Molar"),
    (38, "Lower Left Third Molar Wisdom Tooth"),

    (41, "Lower Right Central Incisor"),
    (42, "Lower Right Lateral Incisor"),
    (43, "Lower Right Canine"),
    (44, "Lower Right First Premolar"),
    (45, "Lower Right Second Premolar"),
    (46, "Lower Right First Molar"),
    (47, "Lower Right Second Molar"),
    (48, "Lower Right Third Molar Wisdom Tooth"),

    (103, "Left Mandibular Incisive Canal"),
    (104, "Right Mandibular Incisive Canal"),
    (105, "Lingual Canal"),

    (111, "Upper Right Central Incisor Pulp"),
    (112, "Upper Right Lateral Incisor Pulp"),
    (113, "Upper Right Canine Pulp"),
    (114, "Upper Right First Premolar Pulp"),
    (115, "Upper Right Second Premolar Pulp"),
    (116, "Upper Right First Molar Pulp"),
    (117, "Upper Right Second Molar Pulp"),
    (118, "Upper Right Third Molar Wisdom Tooth Pulp"),

    (121, "Upper Left Central Incisor Pulp"),
    (122, "Upper Left Lateral Incisor Pulp"),
    (123, "Upper Left Canine Pulp"),
    (124, "Upper Left First Premolar Pulp"),
    (125, "Upper Left Second Premolar Pulp"),
    (126, "Upper Left First Molar Pulp"),
    (127, "Upper Left Second Molar Pulp"),
    (128, "Upper Left Third Molar Wisdom Tooth Pulp"),

    (131, "Lower Left Central Incisor Pulp"),
    (132, "Lower Left Lateral Incisor Pulp"),
    (133, "Lower Left Canine Pulp"),
    (134, "Lower Left First Premolar Pulp"),
    (135, "Lower Left Second Premolar Pulp"),
    (136, "Lower Left First Molar Pulp"),
    (137, "Lower Left Second Molar Pulp"),
    (138, "Lower Left Third Molar Wisdom Tooth Pulp"),

    (141, "Lower Right Central Incisor Pulp"),
    (142, "Lower Right Lateral Incisor Pulp"),
    (143, "Lower Right Canine Pulp"),
    (144, "Lower Right First Premolar Pulp"),
    (145, "Lower Right Second Premolar Pulp"),
    (146, "Lower Right First Molar Pulp"),
    (147, "Lower Right Second Molar Pulp"),
    (148, "Lower Right Third Molar Wisdom Tooth Pulp"),
]


orig_to_new = {0: 0}
new_to_orig = {0: 0}
new_labels = {"background": 0}

for new_id, (orig_id, name) in enumerate(RAW_LABELS, start=1):
    orig_to_new[orig_id] = new_id
    new_to_orig[new_id] = orig_id
    new_labels[name] = new_id


def n(raw_id: int) -> int:
    return orig_to_new[raw_id]


nodes = []
nodes_by_id = {}
label_to_path = {0: []}
class_from_path = {}
next_node_id = 0


def add_node(parent_id, node_name, source_labels):
    global next_node_id

    node_id = next_node_id
    next_node_id += 1

    if parent_id is None:
        path = [node_id]
        level = 0
    else:
        parent = nodes_by_id[parent_id]
        path = parent["path"] + [node_id]
        level = parent["level"] + 1

    node = {
        "node_id": node_id,
        "parent_id": parent_id,
        "children": [],
        "node_name": node_name,
        "level": level,
        "path": path,
        "source_labels": sorted(set(source_labels)),
        "embedding_id": node_id,
    }

    nodes.append(node)
    nodes_by_id[node_id] = node

    if parent_id is not None:
        nodes_by_id[parent_id]["children"].append(node_id)

    return node_id


def add_leaf(parent_id, node_name, label):
    node_id = add_node(parent_id, node_name, [label])
    path = nodes_by_id[node_id]["path"]

    label_to_path[label] = path
    class_from_path[",".join(map(str, path))] = label

    return node_id


def add_tooth(parent_id, tooth_name, tooth_label, pulp_label):
    """
    The tooth body itself is a class, and pulp is its child class.
    """
    tooth_node = add_node(parent_id, tooth_name, [tooth_label, pulp_label])
    tooth_path = nodes_by_id[tooth_node]["path"]

    label_to_path[tooth_label] = tooth_path
    class_from_path[",".join(map(str, tooth_path))] = tooth_label

    pulp_node = add_leaf(tooth_node, f"{tooth_name}_pulp", pulp_label)
    return tooth_node, pulp_node


def new_list(raw_ids):
    return [n(i) for i in raw_ids]


jaw_raw = [1, 2]
canal_raw = [3, 4, 103, 104, 105]
sinus_airway_raw = [5, 6, 7]
material_raw = [8, 9, 10]

tooth_raw = (
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)

pulp_raw = (
    list(range(111, 119))
    + list(range(121, 129))
    + list(range(131, 139))
    + list(range(141, 149))
)

all_fg = new_list([x for x, _ in RAW_LABELS])


root = add_node(None, "foreground", all_fg)

# Anatomy branch
anatomy = add_node(root, "anatomy", new_list(jaw_raw + canal_raw + sinus_airway_raw))

jaws = add_node(anatomy, "jawbones", new_list(jaw_raw))
add_leaf(jaws, "lower_jawbone", n(1))
add_leaf(jaws, "upper_jawbone", n(2))

canals = add_node(anatomy, "canals", new_list(canal_raw))

iac = add_node(canals, "inferior_alveolar_canal", new_list([3, 4]))
add_leaf(iac, "left_inferior_alveolar_canal", n(3))
add_leaf(iac, "right_inferior_alveolar_canal", n(4))

incisive = add_node(canals, "mandibular_incisive_canal", new_list([103, 104]))
add_leaf(incisive, "left_mandibular_incisive_canal", n(103))
add_leaf(incisive, "right_mandibular_incisive_canal", n(104))

add_leaf(canals, "lingual_canal", n(105))

sinus_airway = add_node(anatomy, "sinus_airway", new_list(sinus_airway_raw))

sinus = add_node(sinus_airway, "maxillary_sinus", new_list([5, 6]))
add_leaf(sinus, "left_maxillary_sinus", n(5))
add_leaf(sinus, "right_maxillary_sinus", n(6))

add_leaf(sinus_airway, "pharynx", n(7))

# Dental material branch
materials = add_node(root, "dental_materials", new_list(material_raw))
add_leaf(materials, "bridge", n(8))
add_leaf(materials, "crown", n(9))
add_leaf(materials, "implant", n(10))

# Teeth branch
teeth = add_node(root, "teeth", new_list(tooth_raw + pulp_raw))

upper_raw = list(range(11, 19)) + list(range(21, 29)) + list(range(111, 119)) + list(range(121, 129))
lower_raw = list(range(31, 39)) + list(range(41, 49)) + list(range(131, 139)) + list(range(141, 149))

upper_teeth = add_node(teeth, "upper_teeth", new_list(upper_raw))
lower_teeth = add_node(teeth, "lower_teeth", new_list(lower_raw))

quadrants = [
    ("upper_right_quadrant", upper_teeth, list(range(11, 19)), list(range(111, 119))),
    ("upper_left_quadrant", upper_teeth, list(range(21, 29)), list(range(121, 129))),
    ("lower_left_quadrant", lower_teeth, list(range(31, 39)), list(range(131, 139))),
    ("lower_right_quadrant", lower_teeth, list(range(41, 49)), list(range(141, 149))),
]

tooth_names = [
    "central_incisor",
    "lateral_incisor",
    "canine",
    "first_premolar",
    "second_premolar",
    "first_molar",
    "second_molar",
    "third_molar_wisdom_tooth",
]

for quadrant_name, parent_id, tooth_ids, pulp_ids in quadrants:
    q_labels = new_list(tooth_ids + pulp_ids)
    q_node = add_node(parent_id, quadrant_name, q_labels)

    for tooth_name, tooth_id, pulp_id in zip(tooth_names, tooth_ids, pulp_ids):
        add_tooth(
            q_node,
            f"{quadrant_name}_{tooth_name}",
            n(tooth_id),
            n(pulp_id),
        )


# Reconstruction priority:
# small/deep structures first, then materials, teeth, sinus/airway, jaws.
class_priority_raw = (
    pulp_raw
    + [3, 4, 103, 104, 105]
    + [8, 9, 10]
    + tooth_raw
    + [5, 6, 7]
    + [1, 2]
)

tree = {
    "task_name": "ToothFairy3_HBC_contiguous",
    "background_label": 0,
    "ignore_label": -1,
    "root_node_id": 0,
    "nodes": nodes,
    "label_to_path": label_to_path,
    "reconstruction": {
        "strategy": "deepest_first",
        "class_priority": new_list(class_priority_raw),
        "class_from_path": class_from_path,
    },
}

OUT_YAML.write_text(
    yaml.safe_dump(tree, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)

OUT_MAP.write_text(
    json.dumps(
        {
            "orig_to_new": {str(k): v for k, v in orig_to_new.items()},
            "new_to_orig": {str(k): v for k, v in new_to_orig.items()},
            "new_dataset_json_labels": new_labels,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print(f"Wrote {OUT_YAML}")
print(f"Wrote {OUT_MAP}")
print(f"num_nodes = {len(nodes)}")
print(f"num_classes including background = {len(new_labels)}")
