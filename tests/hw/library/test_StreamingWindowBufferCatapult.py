import csnake
import numpy as np

from .base_catapult_test import BaseCatapultTest


class TestCatapultStreamingWindowBuffer(BaseCatapultTest):
    backend = "catapult"

    @property
    def unit_filename(self):
        return "StreamingWindowBuffer"

    def generate_hls_script(self, *args, **kwargs):
        script = super().generate_hls_script(*args, **kwargs)
        return script.replace(
            "go assembly", "directive set -CLOCK_OVERHEAD 0\ngo assembly"
        )

    def generate_config_file(self, config_dict):
        input_tensor = np.random.randint(
            -128,
            127,
            size=(
                1,
                config_dict["IN_CH"],
                config_dict["IN_HEIGHT"],
                config_dict["IN_WIDTH"],
            ),
            dtype=np.int8,
        )

        cwr = csnake.CodeWriter()
        cwr.include("<array>")
        cwr.include("<ac_int.h>")
        cwr.add_line("namespace test_config {")
        cwr.indent()
        for key, value in config_dict.items():
            cwr.add_line(f"const int {key} = {value};")
        cwr.add_line("using TData = ac_int<INPUT_DATAWIDTH, true>;")
        cwr.add_line("using TWord = std::array<TData, CH_PAR>;")
        cwr.add_lines(
            csnake.Variable(
                "input_tensor", primitive="TData", value=input_tensor
            ).generate_initialization()
        )
        cwr.dedent()
        cwr.add_line("}")
        return cwr.code

    def test_3x3_window_wpar4(self, hls_steps):
        np.random.seed(42)
        self.run(
            {
                "INPUT_DATAWIDTH": 8,
                "IN_HEIGHT": 28,
                "IN_WIDTH": 28,
                "IN_CH": 4,
                "FH": 3,
                "FW": 3,
                "STRIDE_H": 1,
                "STRIDE_W": 1,
                "PAD_T": 1,
                "PAD_B": 1,
                "PAD_L": 1,
                "PAD_R": 1,
                "DIL_H": 1,
                "DIL_W": 1,
                "CH_PAR": 2,
                "W_PAR": 4,
                "PIPELINE_DEPTH": 5,
            },
            hls_steps,
        )
