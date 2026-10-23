"""Parameter publication must survive replacing ordered NORM with RMS_A8."""
import copy
import unittest

from compiler.tvm_backend import qwen25_static_full_token as full
from compiler.traditional import npu_assembler


class FusedNormParameterDependencies(unittest.TestCase):
    def graph(self, layer=1, projection="q_proj"):
        root = f"full.layer{layer}"
        suffix = ("input_norm.parameters" if projection == "q_proj"
                  else "post_attention_norm.constants")
        producer = {"name": f"{root}.{suffix}", "engine": "dma"}
        state = {"name": f"{root}.state", "engine": "dma"}
        consumer = {
            "name": f"{root}.mqr4.{projection}.{projection}_dynamic_a8",
            "engine": "complex", "opcode": "RMS_A8",
            "depends_on": [state["name"]],
        }
        return [producer, state, consumer]

    def test_both_norm_roles_wait_for_state_and_parameter_publication(self):
        for layer in (0, 1, 23):
            for projection in ("q_proj", "gate_proj"):
                with self.subTest(layer=layer, projection=projection):
                    graph = self.graph(layer, projection)
                    full._bind_fused_norm_parameter_dependencies(graph, layer=layer)
                    self.assertEqual(graph[-1]["depends_on"],
                                     [graph[1]["name"], graph[0]["name"]])
                    self.assertNotIn("flags", graph[-1])
                    full._append_reusable_event_pool(graph, "test")
                    signals, waits = npu_assembler.allocate_dependency_events(graph)
                    self.assertNotEqual(signals[graph[0]["name"]],
                                        npu_assembler.EVENT_NONE)
                    self.assertEqual(set(waits[graph[2]["name"]]),
                                     {signals[graph[0]["name"]],
                                      signals[graph[1]["name"]]})

    def test_idempotent_and_legacy_dynamic_a8_unchanged(self):
        graph = self.graph()
        full._bind_fused_norm_parameter_dependencies(graph, layer=1)
        first = copy.deepcopy(graph)
        full._bind_fused_norm_parameter_dependencies(graph, layer=1)
        self.assertEqual(first, graph)
        graph[-1]["opcode"] = "DYNAMIC_A8"
        graph[-1]["depends_on"] = [graph[1]["name"]]
        first = copy.deepcopy(graph)
        full._bind_fused_norm_parameter_dependencies(graph, layer=1)
        self.assertEqual(first, graph)

    def test_missing_producer_and_full_wait_set_fail_closed(self):
        graph = self.graph()
        with self.assertRaises(full.Qwen25StaticFullTokenError):
            full._bind_fused_norm_parameter_dependencies(graph[1:], layer=1)
        graph[-1]["depends_on"].append("another.required.producer")
        with self.assertRaises(full.Qwen25StaticFullTokenError):
            full._bind_fused_norm_parameter_dependencies(graph, layer=1)


if __name__ == "__main__":
    unittest.main()
