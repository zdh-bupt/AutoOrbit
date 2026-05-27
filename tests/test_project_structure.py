import importlib
import unittest


class ProjectStructureTests(unittest.TestCase):
    def test_core_packages_are_importable(self):
        modules = [
            ("autoorbit.data.preprocess", False),
            ("autoorbit.utils.config", False),
            ("autoorbit.data.dataset", True),
            ("autoorbit.models.fno", True),
            ("autoorbit.losses.physics_informed", True),
            ("autoorbit.maneuvers.correction", True),
            ("autoorbit.training.trainer", True),
            ("autoorbit.training.callbacks", True),
            ("autoorbit.evaluation.inference", True),
        ]

        for module_name, requires_torch in modules:
            with self.subTest(module=module_name):
                try:
                    importlib.import_module(module_name)
                except ModuleNotFoundError as exc:
                    if requires_torch and exc.name == "torch":
                        self.skipTest("torch is not installed in this environment")
                    raise


if __name__ == "__main__":
    unittest.main()
