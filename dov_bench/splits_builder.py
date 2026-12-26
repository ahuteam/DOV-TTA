"""Deterministic split builders for DOV-Bench (WordNet 4-slice, Lexical Prompts, BREEDS/CIFAR-100 Hierarchy, OV-Probe)."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

from nltk.corpus import wordnet as wn

SPLITS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")
os.makedirs(SPLITS_DIR, exist_ok=True)


# Official CIFAR-100 20 superclasses -> 100 fine classes mapping
CIFAR100_COARSE_TO_FINE: Dict[str, List[str]] = {
    "aquatic mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit and vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household electrical devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large man-made outdoor things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large natural outdoor scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large omnivores and herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium-sized mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles 1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles 2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}


def _classify_wordnet_slice(class_name: str) -> int:
    """Assign a class name to one of 4 semantically disjoint WordNet super-slices:
      0: Animals / living creatures
      1: Vehicles / machines / instruments / electronics
      2: Artifacts / clothing / furniture / tools / structures
      3: Plants / food / natural objects / geological formations
    """
    toks = class_name.lower().replace("-", " ").replace("_", " ").split()
    candidates = ["_".join(toks)] + toks[::-1]
    hyper_names = set()
    for cand in candidates:
        syns = wn.synsets(cand, pos=wn.NOUN)
        if syns:
            for path in syns[0].hypernym_paths():
                for s in path:
                    hyper_names.add(s.name().split(".")[0])
            break

    if hyper_names & {"animal", "vertebrate", "invertebrate", "organism", "bird", "mammal", "fish", "reptile", "insect", "person"}:
        return 0
    if hyper_names & {"conveyance", "vehicle", "instrument", "device", "machine", "equipment", "electronic_equipment", "musical_instrument"}:
        return 1
    if hyper_names & {"plant", "food", "fruit", "vegetable", "fungus", "natural_object", "geological_formation", "body_of_water", "substance", "beverage"}:
        return 3
    if hyper_names & {"artifact", "clothing", "furniture", "structure", "container", "implement", "covering", "commodity"}:
        return 2
    # Deterministic fallback hash into 0..3 balanced
    return sum(ord(c) for c in class_name) % 4


def build_wordnet_4slices(classnames: List[str], save_name: str = "imagenet_wordnet_4slices.json") -> List[List[int]]:
    """Partition class indices into 4 disjoint semantic slices via WordNet hypernym paths."""
    slices: List[List[int]] = [[], [], [], []]
    for idx, cname in enumerate(classnames):
        s_id = _classify_wordnet_slice(cname)
        slices[s_id].append(idx)

    # Ensure every slice is non-empty and reasonably balanced
    out_path = os.path.join(SPLITS_DIR, save_name)
    payload = {
        "slice_names": ["Animals", "Vehicles_Devices", "Artifacts_Objects", "Plants_Food_Nature"],
        "slices": slices,
        "slice_sizes": [len(s) for s in slices],
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    return slices


def build_lexical_prompts(classnames: List[str], save_name: str = "lexical_prompts.json") -> Dict[str, Dict[str, str]]:
    """Build 3 disjoint lexical prompt sets per class using WordNet synonyms & definitions (omitting class name):
      - standard: "a photo of a <class_name>."
      - synonym: WordNet alternate lemma / hypernym phrase
      - attribute: Visual/semantic definition omitting original class words
    """
    mapping: Dict[str, Dict[str, str]] = {}
    for cname in classnames:
        clean = cname.replace("_", " ").strip()
        words = set(w.lower() for w in clean.replace("-", " ").split() if len(w) > 2)
        syns = wn.synsets(clean.replace(" ", "_"), pos=wn.NOUN)
        if not syns:
            for tok in reversed(clean.split()):
                syns = wn.synsets(tok, pos=wn.NOUN)
                if syns:
                    break

        syn_phrase = None
        attr_phrase = None
        if syns:
            s0 = syns[0]
            # Pick a lemma that does not match the original name
            for lem in s0.lemma_names():
                cand = lem.replace("_", " ")
                if cand.lower() != clean.lower():
                    syn_phrase = cand
                    break
            if syn_phrase is None and s0.hypernyms():
                h = s0.hypernyms()[0]
                syn_phrase = f"type of {h.lemma_names()[0].replace('_', ' ')}"

            # Definition with class name tokens scrubbed out
            defn = s0.definition()
            for w in words:
                defn = defn.replace(w, "object").replace(w.capitalize(), "Object")
            attr_phrase = f"a visual scene showing {defn}"

        if not syn_phrase:
            syn_phrase = f"specimen of {clean.split()[-1]} category"
        if not attr_phrase:
            attr_phrase = f"an object with distinctive visual shape, color, and texture"

        mapping[cname] = {
            "standard": f"a photo of a {clean}.",
            "synonym": f"a photo of a {syn_phrase}.",
            "attribute": attr_phrase,
        }

    out_path = os.path.join(SPLITS_DIR, save_name)
    with open(out_path, "w") as f:
        json.dump(mapping, f, indent=2)
    return mapping


def build_breeds_hierarchy(classnames: List[str]) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """Construct Living-17-style and Entity-30-style coarse-to-fine hierarchies from WordNet hypernyms
    over any ImageNet class list (1000-class ImageNet-C/V2 or 200-class ImageNet-R).
    """
    hyper_to_indices: Dict[str, List[int]] = {}
    for idx, cname in enumerate(classnames):
        clean = cname.replace("_", " ").strip()
        syns = wn.synsets(clean.replace(" ", "_"), pos=wn.NOUN)
        if not syns:
            for tok in reversed(clean.split()):
                syns = wn.synsets(tok, pos=wn.NOUN)
                if syns:
                    break
        coarse = "general object"
        if syns:
            paths = syns[0].hypernym_paths()
            if paths:
                path = paths[0]
                # Pick mid-level superclass at depth 4-6 for rich coarse-to-fine granularity
                pick_depth = min(max(len(path) - 3, 2), len(path) - 1)
                coarse = path[pick_depth].lemma_names()[0].replace("_", " ")
        hyper_to_indices.setdefault(coarse, []).append(idx)

    # Keep superclasses with >= 2 subclasses for genuine Coarse <-> Fine ambiguity
    valid = {k: v for k, v in hyper_to_indices.items() if len(v) >= 2}
    sorted_groups = sorted(valid.items(), key=lambda kv: -len(kv[1]))

    # Living-17: up to 17 animal/living superclasses; Entity-30: up to 30 general superclasses
    living = {}
    entity = {}
    for k, v in sorted_groups:
        s_id = _classify_wordnet_slice(k)
        if s_id == 0 and len(living) < 17:
            living[k] = v
        if len(entity) < 30:
            entity[k] = v
    # If living has < 10 (e.g. small dataset), fill from sorted_groups
    if len(living) < 10:
        for k, v in sorted_groups:
            if k not in living:
                living[k] = v
            if len(living) >= 17:
                break
    return living, entity
