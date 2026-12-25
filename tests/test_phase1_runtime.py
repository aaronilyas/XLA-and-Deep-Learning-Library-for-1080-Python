import gc

import numpy as np
import pytest

import xla1080
from xla1080 import (
    DEFAULT_ALIGN,
    DeviceContext,
    GpuEvent,
    PinnedBuffer,
    PinnedBufferPool,
    PtxModule,
    RegionKind,
    StreamKind,
    TensorData,
    ThreeRegionArena,
    ThreeRegionSpec,
    TimingEvent,
    VramArena,
    XlaError,
    XlaRuntimeError,
    _core,
)


def test_exception_hierarchy() -> None:
    assert issubclass(XlaError, Exception)
    assert issubclass(XlaRuntimeError, XlaError)
    assert issubclass(xla1080.XlaIrError, XlaError)
    assert issubclass(xla1080.XlaCodegenError, XlaError)
    assert issubclass(xla1080.XlaCheckpointError, XlaError)


def test_device_props_and_streams(gpu_ctx: DeviceContext) -> None:
    props = gpu_ctx.props
    assert props.ordinal == 0
    assert props.sm_count > 0
    assert props.total_vram_bytes > 0
    assert props.warp_size == 32
    assert gpu_ctx.default_arch() in ("sm_61", "sm_52")

    cs = gpu_ctx.compute_stream()
    tx = gpu_ctx.tx_stream()
    rx = gpu_ctx.rx_stream()
    assert cs.kind == StreamKind.Compute
    assert tx.kind == StreamKind.Tx
    assert rx.kind == StreamKind.Rx

    ev = GpuEvent(gpu_ctx)
    ev.record(cs)
    ev.synchronize()
    assert ev.is_complete()

    t0 = TimingEvent(gpu_ctx)
    t1 = TimingEvent(gpu_ctx)
    t0.record(cs)
    t1.record(cs)
    t1.synchronize()
    assert TimingEvent.elapsed_ms(t0, t1) >= 0.0
    gpu_ctx.sync_all()


def test_pinned_buffer_zero_copy_numpy_view(gpu_ctx: DeviceContext) -> None:
    pb = PinnedBuffer(gpu_ctx, 4096)
    view_u8 = np.asarray(pb)
    assert view_u8.shape == (4096,)
    assert view_u8.dtype == np.uint8
    assert view_u8.ctypes.data == pb.data_ptr()
    assert view_u8.flags.writeable

    # Mutate through NumPy and verify Rust sees the exact same bytes.
    view_u8[:4] = np.array([10, 20, 30, 40], dtype=np.uint8)
    assert pb.to_bytes()[:4] == bytes([10, 20, 30, 40])

    # Typed zero-copy float32 view.
    view_f32 = pb.view(dtype=np.float32, shape=(1024,))
    assert view_f32.ctypes.data == pb.data_ptr()
    view_f32[0] = 3.25
    assert np.frombuffer(pb.to_bytes()[:4], dtype=np.float32)[0] == 3.25

    # Resizing while views exist must fail with BufferError.
    with pytest.raises(BufferError):
        pb.set_len(128)
    del view_u8, view_f32
    pb.set_len(128)
    assert len(pb) == 128

    # Pool reuse and view safety.
    pool = PinnedBufferPool(gpu_ctx)
    with pool.acquire(1024) as p1:
        ptr1 = p1.data_ptr()
        v1 = np.asarray(p1)
        assert v1.ctypes.data == ptr1
        with pytest.raises(BufferError):
            p1.release()
        del v1
    stats = pool.stats()
    assert stats.pool_misses == 1
    assert stats.pooled_buffers == 1
    with pool.acquire(1024) as p2:
        assert p2.data_ptr() == ptr1
    assert pool.stats().pool_hits == 1


def test_arena_roundtrips_validation_and_async_dma(gpu_ctx: DeviceContext) -> None:
    arena = VramArena(gpu_ctx, 1024 * 1024)
    assert arena.capacity >= 1024 * 1024
    assert arena.used == 0

    mark = arena.checkpoint()
    with pytest.raises(XlaRuntimeError):
        arena.restore(arena.capacity + 1)

    for dtype in (np.float32, np.float16, np.int8, np.uint8, np.uint32, np.int32):
        src = np.arange(32, dtype=dtype)
        dev = arena.alloc_from_numpy(src)
        assert dev.shape == [32]
        out = dev.to_numpy()
        assert out.dtype == dtype
        assert np.array_equal(out, src)

    # Reject non-contiguous and dtype mismatches cleanly.
    big = np.arange(64, dtype=np.float32).reshape(8, 8)
    non_contig = big[:, ::2]
    dev_f32 = arena.alloc_tensor([8, 4], np.float32)
    with pytest.raises(ValueError):
        dev_f32.copy_from_numpy(non_contig)
    with pytest.raises(TypeError):
        dev_f32.copy_from_numpy(np.zeros((8, 4), dtype=np.float16))

    # Safe async H2D/D2H via PinnedBuffer + AsyncTransfer.
    pb_in = PinnedBuffer(gpu_ctx, 128)
    pb_out = PinnedBuffer(gpu_ctx, 128)
    arr_in = pb_in.view(dtype=np.float32, shape=(32,))
    arr_in[:] = np.linspace(-1.0, 1.0, 32, dtype=np.float32)
    dev_async = arena.alloc_tensor([32], np.float32)
    tx_in = dev_async.copy_from_pinned_async(pb_in)
    tx_in.stream_wait(gpu_ctx.tx_stream())
    tx_out = dev_async.copy_to_pinned_async(pb_out)
    tx_out.wait()
    assert tx_in.is_complete()
    assert tx_out.is_complete()
    arr_out = pb_out.view(dtype=np.float32, shape=(32,))
    assert np.allclose(arr_out, arr_in)
    del arr_in, arr_out

    # Arena restore check.
    arena.restore(mark)
    assert arena.used == mark


def test_cuda_array_interface_dlpack_and_gc_order() -> None:
    ctx = DeviceContext(0)
    arena = VramArena(ctx, 64 * 1024)
    src = np.arange(16, dtype=np.float32).reshape(4, 4)
    buf = arena.alloc_from_numpy(src)
    ptr = buf.device_ptr

    iface = buf.__cuda_array_interface__
    assert iface["version"] == 3
    assert iface["shape"] == (4, 4)
    assert iface["typestr"] == "<f4"
    assert iface["data"] == (ptr, False)
    assert iface["strides"] is None
    assert buf.__dlpack_device__() == (2, 0)

    # Zero-host-copy D2D import via __cuda_array_interface__.
    dst = arena.alloc_tensor([4, 4], np.float32)
    dst.copy_from_cuda_array(buf)
    assert np.array_equal(dst.to_numpy(), src)

    # DLPack capsule keeps arena and DeviceContext alive even after deleting Python refs.
    cap_consumed = buf.__dlpack__()
    cap_unconsumed = buf.__dlpack__()
    del dst, buf, arena, ctx
    gc.collect()

    meta = _core._inspect_dlpack_capsule(cap_consumed, consume=True)
    assert meta["data_ptr"] == ptr
    assert meta["device_type"] == 2
    assert meta["device_id"] == 0
    assert meta["dtype_code"] == 2
    assert meta["dtype_bits"] == 32
    assert meta["shape"] == [4, 4]
    assert meta["strides"] == [4, 1]

    # Deleting both capsules must cleanly free arena & context with zero errors.
    del cap_consumed, cap_unconsumed
    gc.collect()


def test_three_region_arena_and_ptx_launch(gpu_ctx: DeviceContext) -> None:
    spec = ThreeRegionSpec(512, 1024, 3, 2048, DEFAULT_ALIGN)
    assert spec.total_bytes() == 512 + 3 * 1024 + 2048
    tr = ThreeRegionArena(gpu_ctx, spec)
    assert tr.num_slots == 3
    assert tr.region(RegionKind.WeightsAndOptimizer).nbytes == 512
    assert tr.slot(2).offset == 512 + 2 * 1024
    with pytest.raises(XlaRuntimeError):
        tr.slot(3)

    arch = gpu_ctx.default_arch()
    ptx = f"""
.version 7.8
.target {arch}
.address_size 64
.visible .entry add_scalar(
    .param .u64 p_buf,
    .param .u32 p_n,
    .param .f32 p_val
) {{
    .reg .u32 %r_i, %r_n;
    .reg .u64 %rd_ptr, %rd_off;
    .reg .f32 %f_x, %f_v;
    .reg .pred %p0;
    mov.u32 %r_i, %tid.x;
    ld.param.u32 %r_n, [p_n];
    setp.ge.u32 %p0, %r_i, %r_n;
    @%p0 bra DONE;
    ld.param.u64 %rd_ptr, [p_buf];
    ld.param.f32 %f_v, [p_val];
    mul.wide.u32 %rd_off, %r_i, 4;
    add.u64 %rd_ptr, %rd_ptr, %rd_off;
    ld.global.f32 %f_x, [%rd_ptr];
    add.rn.f32 %f_x, %f_x, %f_v;
    st.global.f32 [%rd_ptr], %f_x;
DONE:
    ret;
}}
"""
    mod = PtxModule.load(gpu_ctx, ptx)
    kern = mod.kernel("add_scalar")
    assert kern.jit_stats.registers is not None
    assert kern.jit_stats.spill_stores_bytes in (None, 0)

    arena = VramArena(gpu_ctx, 4096)
    x = np.arange(32, dtype=np.float32)
    buf = arena.alloc_from_numpy(x)
    kern.launch((1, 1, 1), (32, 1, 1), [buf, 32, 2.5])
    gpu_ctx.compute_stream().synchronize()
    assert np.allclose(buf.to_numpy(), x + 2.5)


def test_scalar_zero_dim_buffer_and_dlpack_streams(gpu_ctx: DeviceContext) -> None:
    arena = VramArena(gpu_ctx, 64 * 1024)
    scalar = np.array(3.75, dtype=np.float32)
    assert scalar.ndim == 0

    buf = arena.alloc_from_numpy(scalar)
    assert buf.shape == []
    assert buf.numel == 1
    out = buf.to_numpy()
    assert out.shape == ()
    assert out.dtype == np.float32
    assert float(out) == pytest.approx(3.75)

    buf.copy_from_numpy(np.array(-1.25, dtype=np.float32))
    assert float(buf.to_numpy()) == pytest.approx(-1.25)

    td = TensorData.from_numpy(scalar)
    assert td.shape == []
    assert td.to_numpy().shape == ()
    assert float(td.to_numpy()) == pytest.approx(3.75)

    # DLPack stream protocol: None, -1, 1, GpuStream accepted; 0 rejected.
    c_none = buf.__dlpack__(stream=None)
    c_neg1 = buf.__dlpack__(stream=-1)
    c_one = buf.__dlpack__(stream=1)
    c_tx = buf.__dlpack__(stream=gpu_ctx.tx_stream())
    assert _core._inspect_dlpack_capsule(c_none, consume=True)["ndim"] == 0
    assert _core._inspect_dlpack_capsule(c_neg1, consume=True)["shape"] == []
    assert _core._inspect_dlpack_capsule(c_one, consume=True)["data_ptr"] == buf.device_ptr
    assert _core._inspect_dlpack_capsule(c_tx, consume=True)["data_ptr"] == buf.device_ptr
    with pytest.raises(ValueError):
        buf.__dlpack__(stream=0)
    with pytest.raises(ValueError):
        buf.__dlpack__(stream=-2)
