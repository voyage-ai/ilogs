import sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
hdr = MK.SRC_T[:MK.SRC_T.index("#define GEMM_HS")]
def mk(T, CT, name, TM, TN, SG):
    return f"""
kernel void {name}(device {T}* A [[buffer(0)]], device {T}* B [[buffer(1)]], device {CT}* C [[buffer(2)]],
                 constant int& M [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]]) {{
    auto tA = tensor<device {T}, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M), array<int32_t, 2>{{1, K}});
    auto tB = tensor<device {T}, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(K, N), array<int32_t, 2>{{1, K}});
    auto tC = tensor<device {CT}, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));
    constexpr auto desc = matmul2d_descriptor({TM}, {TN}, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<{SG}>> op;
    auto mA = tA.slice(0, tg.y * {TM}); auto mB = tB.slice(0, tg.x * {TN}); auto mC = tC.slice(tg.x * {TN}, tg.y * {TM});
    op.run(mA, mB, mC);
}}"""
tiles = [(64, 32, 1), (64, 32, 2), (64, 64, 2), (64, 64, 4), (128, 64, 4)]
src = hdr
for TM, TN, SG in tiles:
    src += mk("half", "float", f"h_{TM}_{TN}_{SG}", TM, TN, SG) + mk("int8_t", "int", f"i_{TM}_{TN}_{SG}", TM, TN, SG)
L = torch.mps.compile_shader(src)
M, N, K = 4096, 3072, 2048
g = torch.Generator().manual_seed(0)
Ai = torch.randint(-127, 128, (M, K), generator=g, dtype=torch.int8); Bi = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
ref = (Ai.long() @ Bi.long().T)
Ai, Bi = Ai.to("mps"), Bi.to("mps"); Ah, Bh = Ai.half(), Bi.half()
for TM, TN, SG in tiles:
    for kind, A, B, C in [("half", Ah, Bh, torch.empty(M, N, device="mps")), ("int8", Ai, Bi, torch.empty(M, N, dtype=torch.int32, device="mps"))]:
        f = getattr(L, f"{kind[0]}_{TM}_{TN}_{SG}")
        run = lambda: f(A, B, C, M, N, K, threads=(N // TN * 32 * SG, M // TM, 1), group_size=(32 * SG, 1, 1))
        run(); torch.mps.synchronize()
        ok = torch.equal(C.cpu().long(), ref) if kind == "int8" else None
        t0 = time.time()
        for _ in range(10): run()
        torch.mps.synchronize(); dt = (time.time() - t0) / 10
        print(kind, TM, TN, SG, f"{2 * M * N * K / dt / 1e12:.1f} TOPS", "exact" if ok else ok, flush=True)
