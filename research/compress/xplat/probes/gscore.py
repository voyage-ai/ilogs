import os, sys, time, torch
sys.path.insert(0, "xplat")
import mps_kernels as MK
pre = MK.SRC_T.split("// X fp32 [M, K] -> Xc half")[0]
src = pre + r'''
// score[g, r, s] = 65536 (A0 . B) + 256 (A1 . B) + (A2 . B) for A = [3R, 256] pieces rows (sections of R rows), B [n, 256]
template <int TM, int TN>
inline void gs_body(device half* A, device half* B, device int* O, int R, int n, int ldo, long sA, long sB, long sO, uint3 tg) {
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A + tg.z * sA, dextents<int32_t, 2>(256, 3 * R));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B + tg.z * sB, dextents<int32_t, 2>(256, n));
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false);
    matmul2d<desc, execution_simdgroups<1>> op;
    const int r0 = tg.y * TM, c0 = tg.x * TN;
    auto mB = tB.slice(0, c0);
    auto mA0 = tA.slice(0, r0); auto mA1 = tA.slice(0, R + r0); auto mA2 = tA.slice(0, 2 * R + r0);
    auto x0 = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
    auto x1 = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
    auto x2 = op.template get_destination_cooperative_tensor<decltype(mA0), decltype(mB), float>();
    op.run(mA0, mB, x0); op.run(mA1, mB, x1); op.run(mA2, mB, x2);
    device int* o = O + tg.z * sO;
    #pragma unroll
    for (uint16_t i = 0; i < x0.get_capacity(); ++i) {
        if (x0.is_valid_element(i)) {
            auto ix = x0.get_multidimensional_index(i);
            const int c = c0 + ix[0], r = r0 + ix[1];
            if (r < R && c < n) o[(long)r * ldo + c] = (int)((long)x0[i] * 65536 + (long)x1[i] * 256 + (long)x2[i]);
        }
    }
}
#define GS(NAME, TM, TN) kernel void NAME(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device int* O [[buffer(2)]], \
    constant int& R [[buffer(3)]], constant int& n [[buffer(4)]], constant int& ldo [[buffer(5)]], constant long& sA [[buffer(6)]], \
    constant long& sB [[buffer(7)]], constant long& sO [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]]) { gs_body<TM, TN>(A, B, O, R, n, ldo, sA, sB, sO, tg); }
GS(gs_32x32, 32, 32)
GS(gs_16x32, 16, 32)
GS(gs_32x16, 32, 16)
GS(gs_64x32, 64, 32)
'''
L = torch.mps.compile_shader(src)
G, R, n = 168, 512, 1024
g = torch.Generator().manual_seed(0)
q = torch.randint(-2800, 2800, (G, R, 128), generator=g); k = torch.randint(-2800, 2800, (G, n, 128), generator=g)
def pieces(x):
    a = x.abs(); s = torch.sign(x); s[s == 0] = 1
    return (s * (a >> 8)).half(), (s * (a & 255)).half()
qh, ql = pieces(q); kh, kl = pieces(k)
z = torch.zeros_like(qh)
A = torch.cat([torch.cat([qh, z], -1), torch.cat([ql, qh], -1), torch.cat([z, ql], -1)], 1).to("mps").contiguous()   # [G, 3R, 256]
Bm = torch.cat([kh, kl], -1).to("mps").contiguous()                                                                   # [G, n, 256]
ref_m = MK.gemm_hb(A, Bm, 3 * R, n, 256, 256, 256, 3 * R * 256, n * 256, G)
ref = (ref_m[:, :R].long() * 65536 + ref_m[:, R:2 * R].long() * 256 + ref_m[:, 2 * R:].long())
exact = (q.long() @ k.long().transpose(1, 2))
print("ref == exact", torch.equal(ref.cpu(), exact))
def T(f, n_=10):
    f(); torch.mps.synchronize(); t0 = time.time()
    for _ in range(n_): f()
    torch.mps.synchronize(); return (time.time() - t0) / n_ * 1e3
print(f"gemm_hb 3 pieces fp32: {T(lambda: MK.gemm_hb(A, Bm, 3 * R, n, 256, 256, 256, 3 * R * 256, n * 256, G)):.2f} ms")
for name, tm, tn in (("gs_32x32", 32, 32), ("gs_16x32", 16, 32), ("gs_32x16", 32, 16), ("gs_64x32", 64, 32)):
    O = torch.empty((G, R, n), dtype=torch.int32, device="mps")
    f = lambda: getattr(L, name)(A, Bm, O, R, n, n, 3 * R * 256, n * 256, R * n, threads=[(n + tn - 1) // tn * 32, (R + tm - 1) // tm, G], group_size=[32, 1, 1])
    f(); torch.mps.synchronize()
    print(f"{name}: equal {torch.equal(O.cpu().long(), exact)}, {T(f):.2f} ms")
O = torch.zeros((G, R, n), dtype=torch.int32, device="mps")
L.gs_32x32(A, Bm, O, R, n, n, 3 * R * 256, n * 256, R * n, threads=[(n + 31) // 32 * 32, (R + 31) // 32, G], group_size=[32, 1, 1])
Oc = O.cpu().long()
print("frac equal", (Oc == exact).float().mean().item(), "frac zero", (Oc == 0).float().mean().item())
print(Oc[0, :3, :4]); print(exact[0, :3, :4])
d = (Oc != exact)[0]
print("bad rows", d.any(1).nonzero().flatten()[:10].tolist(), "bad cols", d.any(0).nonzero().flatten()[:10].tolist())
