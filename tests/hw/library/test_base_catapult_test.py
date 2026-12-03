from .base_catapult_test import BaseCatapultTest


class _DirectiveTest(BaseCatapultTest):
    def generate_config_file(self, config_dict):
        return ""

    @property
    def unit_filename(self):
        return "Example"

    def post_assembly_directives(self):
        return ["directive get /wrap_run/core/main"]

    def post_loop_directives(self):
        return ["directive get /wrap_run/core/memory"]

def test_post_assembly_directives_are_emitted_before_extract():
    script = _DirectiveTest().generate_hls_script("/tmp/work")

    assert script.index("go assembly") < script.index("directive get /wrap_run/core/main")
    assert script.index("directive get /wrap_run/core/main") < script.index("go extract")
    assert script.index("go loops") < script.index("directive get /wrap_run/core/memory")
    assert script.index("directive get /wrap_run/core/memory") < script.index("go extract")
