// GPU suffix array -> BWT + SA-order samples, all on the device: only n bytes of BWT and n/s samples come back to the
// host (instead of the 4n-byte SA). Built on libcubwt 1.0.0 (Ilya Grebnov, Apache 2.0; the last version that computes
// suffix arrays), included here unchanged so its internal device buffers are reachable:
//   device_T (text), device_SA (suffix array), device_heads (n bytes scratch -> BWT), device_temp_SA (scratch -> samples)
#include "libcubwt.cu"

__global__ static void fsx_bwt_kernel(const uint32_t* __restrict__ SA, const uint8_t* __restrict__ T, uint8_t* __restrict__ B,
                                      uint32_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x) {
        uint32_t p = SA[i];
        B[i] = T[p ? p - 1 : n - 1];
    }
}

__global__ static void fsx_samp_kernel(const uint32_t* __restrict__ SA, uint32_t* __restrict__ S, uint64_t ns, uint32_t s) {
    for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; k < ns; k += (uint64_t)gridDim.x * blockDim.x)
        S[k] = SA[k * s];
}

// T[0..n) -> B[0..n) (BWT, rows = suffixes of T, cyclic), S[k] = SA[k*s] for k < (n-1)/s+1. Returns 0 or a libcubwt error.
extern "C" int64_t fsx_cubwt_bwt_samples(void* device_storage, const uint8_t* T, uint8_t* B, uint32_t* S, int64_t n, int64_t s) {
    LIBCUBWT_DEVICE_STORAGE* st = (LIBCUBWT_DEVICE_STORAGE*)device_storage;
    if (st == NULL || T == NULL || B == NULL || S == NULL || n < 16 || n > st->max_length || s < 1) return LIBCUBWT_BAD_PARAMETER;
    cudaError_t status;
    if ((status = libcubwt_compute_inverse_suffix_array(st, T, n)) != cudaSuccess) return libcubwt_get_error_code(status);
    if ((status = libcubwt_compute_suffix_array(st, n)) != cudaSuccess) return libcubwt_get_error_code(status);
    const uint64_t ns = (uint64_t)(n - 1) / s + 1;
    fsx_bwt_kernel<<<4096, 256, 0, st->cuda_stream>>>(st->device_SA, st->device_T, st->device_heads, (uint32_t)n);
    fsx_samp_kernel<<<1024, 256, 0, st->cuda_stream>>>(st->device_SA, st->device_temp_SA, ns, (uint32_t)s);
    status = libcubwt_cuda_safe_call(__FILE__, __LINE__, cudaMemcpyAsync(B, st->device_heads, (size_t)n, cudaMemcpyDeviceToHost, st->cuda_stream));
    status = libcubwt_cuda_safe_call(__FILE__, __LINE__, cudaMemcpyAsync(S, st->device_temp_SA, ns * sizeof(uint32_t), cudaMemcpyDeviceToHost, st->cuda_stream), status);
    status = libcubwt_synchronize_cuda_stream(st);
    return status == cudaSuccess ? LIBCUBWT_NO_ERROR : libcubwt_get_error_code(status);
}
