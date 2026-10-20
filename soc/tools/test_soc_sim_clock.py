"""Verify the simulation timebase independently of an NPU model build."""
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest


class SocSimulationClockTests(unittest.TestCase):
    def test_clock_periods_and_delayed_events(self):
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        if not compiler or not shutil.which(compiler[0]):
            self.skipTest("a C++ compiler is required")
        include = Path(__file__).resolve().parents[1] / "sim" / "verilator"
        source = r'''
#include "npu_soc_sim_clock.h"
#include <cassert>
#include <cstdint>
struct Context {
    std::uint64_t time = 0, largest_step = 0;
    void timeInc(std::uint64_t step) {
        if (step > largest_step) largest_step = step;
        time += step;
    }
};
struct Top {
    Context &context;
    bool event_at_1000 = false, event_at_2000 = false;
    void eval() {
        event_at_1000 |= context.time == 1000;
        event_at_2000 |= context.time == 2000;
    }
};
int main() {
    Context context;
    Top top{context};
    npu_soc_sim::advance_half_cycle(context, top);
    assert(context.time == EXPECT_HALF_PS);
    assert(context.largest_step <= 500);
    assert(top.event_at_1000 && top.event_at_2000);
    npu_soc_sim::advance_half_cycle(context, top);
    assert(context.time == 2 * EXPECT_HALF_PS);
}
'''
        with tempfile.TemporaryDirectory(prefix="npu_clock_test_") as tmp:
            cpp = Path(tmp) / "test.cpp"
            cpp.write_text(source)
            for hz, half in ((200000000, 2500), (100000000, 5000), (120000000, 4166)):
                with self.subTest(hz=hz):
                    binary = Path(tmp) / f"clock_{hz}"
                    subprocess.run(
                        compiler + ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                                    f"-I{include}", f"-DNPU_SOC_SIM_CLOCK_HZ={hz}ULL",
                                    f"-DEXPECT_HALF_PS={half}ULL", str(cpp), "-o", str(binary)],
                        check=True, capture_output=True, text=True)
                    subprocess.run([str(binary)], check=True, capture_output=True)


if __name__ == "__main__":
    unittest.main()
