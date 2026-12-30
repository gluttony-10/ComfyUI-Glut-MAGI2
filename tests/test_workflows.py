"""Verify workflow and API serialization without ComfyUI, torch or model files."""
from itertools import combinations
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import nodes


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
STOCK_WIDGETS = {
    "LoadImage": ["image", "upload"],
    "CreateVideo": ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"],
    "SaveVideo": ["filename_prefix", "format", "format.codec", "codec"],
}


def widget_order(node):
    kind = node["type"]
    if kind in STOCK_WIDGETS:
        return STOCK_WIDGETS[kind]
    # Use the actual node declarations, without scanning a ComfyUI installation.
    with patch.object(nodes, "_choices", return_value=(["auto"],)):
        fields = nodes.NODE_CLASS_MAPPINGS[kind].INPUT_TYPES()
    ports = {p["name"] for p in node["inputs"]}
    order = [k for k in fields["required"] if k not in ports]
    order.extend(k for k, spec in fields.get("optional", {}).items()
                 if k not in ports and (isinstance(spec[0], list) or spec[0] in ("BOOLEAN", "INT", "FLOAT", "STRING")))
    if "seed" in order:
        order.insert(order.index("seed") + 1, "control_after_generate")
    return order


class WorkflowTests(unittest.TestCase):
    def test_examples(self):
        cases = [
            ("t2v", "t2v.json", "t2v_api.json", None),
            ("i2v", "i2v.json", "i2v_api.json", 2026),
            ("aviator", "media/aviator-workflow.json", "media/aviator-api.json", 2026),
            ("fox", "media/fox-workflow.json", "media/fox-api.json", None),
        ]
        for mode, graph_name, api_name, seed in cases:
            with self.subTest(mode=mode):
                graph = json.loads((EXAMPLES / graph_name).read_text(encoding="utf-8"))
                api = json.loads((EXAMPLES / api_name).read_text(encoding="utf-8"))
                by_id = {n["id"]: n for n in graph["nodes"]}
                self.assertEqual(len(by_id), len(graph["nodes"]))
                self.assertEqual(set(api), {str(i) for i, n in by_id.items() if n["type"] != "MarkdownNote"})
                self.check_links(graph, by_id, api)
                self.check_layout(by_id)
                generate = next(op["inputs"] for op in api.values() if op["class_type"] == "GlutMAGI2Generate")
                self.assertEqual([op["class_type"] for op in api.values()].count("GlutMAGI2Generate"), 1)
                self.assertNotIn("MAGI2BlockSwap", json.dumps(graph))
                self.assertNotIn("MAGI2BlockSwap", json.dumps(api))
                if mode in ("t2v", "i2v"):
                    self.assertEqual((generate["width"], generate["height"]), (640, 352))
                    self.assertEqual(generate["seed"], 42 if seed is None else seed)
                    create = next(op for op in api.values() if op["class_type"] == "CreateVideo")
                    create_node = by_id[int(next(k for k, op in api.items() if op is create))]
                    self.assertEqual(create_node["widgets_values_named"]["fps"], generate["fps"])
                if mode in ("i2v", "aviator"):
                    load = next(op for op in api.values() if op["class_type"] == "LoadImage")
                    self.assertTrue((EXAMPLES / "media" / load["inputs"]["image"]).is_file() or
                                    (EXAMPLES / load["inputs"]["image"]).is_file())
                    self.assertIn("image", generate)
                if mode in ("t2v", "fox"):
                    self.assertNotIn("image", generate)

    def check_links(self, graph, by_id, api):
        links = {link[0]: link[1:] for link in graph["links"]}
        self.assertEqual(len(links), len(graph["links"]))
        used = []
        for key, op in api.items():
            n = by_id[int(key)]
            self.assertEqual(n["type"], op["class_type"])
            named = n["widgets_values_named"]
            self.assertEqual(n["widgets_values"], [named[k] for k in widget_order(n)], key)
            # Upload button and seed controls are frontend-only. Wires override widget values.
            expected = {k: v for k, v in named.items() if k not in ("upload", "control_after_generate")}
            for slot, port in enumerate(n["inputs"]):
                link = port["link"]
                if link is None:
                    continue
                used.append(link)
                source, output, target, dest, kind = links[link]
                self.assertEqual((target, dest, kind), (n["id"], slot, port["type"]))
                out = by_id[source]["outputs"][output]
                self.assertIn(link, out["links"])
                self.assertEqual(out["type"], kind)
                expected[port["name"]] = [str(source), output]
            self.assertEqual(op["inputs"], expected, key)
        self.assertCountEqual(used, links.keys())

    def check_layout(self, by_id):
        # Allow room above each node for its title bar.
        for a, b in combinations(by_id.values(), 2):
            self.assertTrue(any(
                first["pos"][axis] + first["size"][axis] + gap <= second["pos"][axis]
                for first, second in ((a, b), (b, a)) for axis, gap in ((0, 0), (1, 32))
            ), f"Overlapping nodes {a['id']} and {b['id']}")
