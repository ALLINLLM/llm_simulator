# tests/test_packages.py
def test_comm_exports():
    from llmsim.comm import QuantSpec, DTYPE_BYTES
    assert DTYPE_BYTES["fp8"] == 1.0 and QuantSpec().method == "bf16"

def test_config_exports():
    from llmsim.config import (FrameworkConfig, SimConfig, ParallelConfig,
                               framework_from_dict, sim_config_from_dict)
    assert FrameworkConfig().quant == "bf16"

def test_packages_are_regular_packages():
    import llmsim.comm, llmsim.config, pathlib
    assert (pathlib.Path(llmsim.comm.__file__).parent / "__init__.py").exists()
    assert (pathlib.Path(llmsim.config.__file__).parent / "__init__.py").exists()
