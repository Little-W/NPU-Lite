from __future__ import annotations

import unittest
from compiler.traditional import npu_model_compiler as compiler


class AdmissionWindowTests(unittest.TestCase):
    def test_speculative_load_chain_leaves_room_for_independent_compute(self):
        # A two-entry admission window must expose both engines. Otherwise
        # the independent Matrix cannot run until an entire DMA chain drains.
        loads = [compiler.VirtualTask(
            name=f"future_load_{index}", engine="dma", opcode="LOAD",
            reads=(), writes=(), descriptor={},
            planning={"runtime_load_chain": True,
                      "prefetch_first_compute_use": 64 + index},
            extra_after=() if index == 0 else (f"future_load_{index-1}",),
        ) for index in range(8)]
        matrix = compiler.VirtualTask(
            name="independent_matrix", engine="matrix", opcode="GEMM",
            reads=(), writes=(), descriptor={},
        )
        tasks = [*loads, matrix]
        deps = {task.name: task.extra_after for task in tasks}
        order = compiler.schedule_parallel_admission(tasks, deps)
        self.assertEqual({task.engine for task in order[:2]}, {"dma", "matrix"})
        self.assertEqual({task.name for task in order}, set(deps))
        position = {task.name: index for index, task in enumerate(order)}
        for consumer, producers in deps.items():
            for producer in producers:
                self.assertLess(position[producer], position[consumer])


if __name__ == "__main__":
    unittest.main()
