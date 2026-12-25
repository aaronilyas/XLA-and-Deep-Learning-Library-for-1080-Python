import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-gpu",
        action="store_true",
        default=False,
        help="Fail instead of skipping if no CUDA GPU driver is available.",
    )


def has_cuda_gpu() -> bool:
    try:
        from xla1080 import DeviceContext

        _ctx = DeviceContext(0)
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def gpu_ctx(request: pytest.FixtureRequest):
    from xla1080 import DeviceContext

    require = bool(request.config.getoption("--require-gpu"))
    try:
        return DeviceContext(0)
    except Exception as exc:
        if require:
            raise
        pytest.skip(f"CUDA GPU unavailable: {exc}")
