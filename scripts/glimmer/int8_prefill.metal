// Adapted from ExecuTorch's INT8_INT4_AFFINE_GEMM and MLX's quantized_nax.h.
// See int8_prefill.LICENSE for the upstream notices.
constexpr int stride = 128 + 48;  // Keep the 128-byte rows on different threadgroup banks.
const int tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const int m0 = threadgroup_position_in_grid.y * 64 + simdgroup_index_in_threadgroup * 16;
const int n0 = threadgroup_position_in_grid.x * 64;
const int row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int col = (((lane >> 2) & 2) | (lane & 1)) * 8;
const device uint2* top = (device const uint2*)(packed + (m0 + row) * K + col);
const device uint2* bottom = top + K;

matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> op;
using Tile = tensor<threadgroup int8_t, extents<int, 32, 64>, tensor_inline>;
auto a = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto dots = op.get_destination_cooperative_tensor<remove_addrspace_t<decltype(a)>, Tile, int>();
float result[32] = {};
for (ushort i = 0; i < 32; ++i) dots[i] = 0;

// Two threads stage a channel. Each SIMD group reuses it across 16 tokens.
threadgroup uint4 buffers[2][64 * stride / 16];
const int channel = tid / 2, offset = (tid % 2) * 32;
const device uint4* src = (device const uint4*)weight + ((n0 + channel) * K + offset) / 32;
uint4 words[2] = {src[0], src[2]};
uint2 x0 = top[0], x1 = bottom[0];
for (int k = 0; k < K; k += 128) {
    auto tile = (threadgroup int8_t*)buffers[(k / 128) & 1];
    #pragma clang loop unroll(full)
    for (ushort h = 0; h < 2; ++h) {
        auto dst = (threadgroup uint4*)(tile + channel * stride + offset + h * 64);
        // Center the unsigned codes at 8 without carries across byte boundaries.
        dst[0] = ((words[h] & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
        dst[1] = (((words[h] >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
        if (k + 128 < K) words[h] = src[(k + 128) / 32 + 2 * h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < 128; j += 32) {
        int next = k + j + 32 < K ? (k + j + 32) / 8 : 0;
        uint2 next0 = top[next], next1 = bottom[next];
        #pragma clang loop unroll(full)
        for (ushort c = 0; c < 4; ++c) {
            a[c] = as_type<char4>(x0.x)[c];
            a[c + 4] = as_type<char4>(x1.x)[c];
            a[c + 8] = as_type<char4>(x0.y)[c];
            a[c + 12] = as_type<char4>(x1.y)[c];
        }
        Tile w(tile + j, extents<int, 32, 64>(), array<int, 2>{1, stride});
        op.run(a, w, dots);
        x0 = next0;
        x1 = next1;
    }
    if (k % 256 == 128) {
        const int group = k / 256;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 32; ++i) {
            auto pos = dots.get_multidimensional_index(i);
            int w = group * N + n0 + pos[0];
            int x = group * sums_shape[1] + m0 + pos[1];
            float dot = fma(float(dots[i]), float(scales[w]), float(sums[x]) * float(biases[w]));
            result[i] = fma(dot, gains[x], result[i]);
            dots[i] = 0;
        }
    }
}
#pragma clang loop unroll(full)
for (ushort i = 0; i < 32; ++i) {
    auto pos = dots.get_multidimensional_index(i);
    int m = m0 + pos[1];
    if (m < input_shape[1]) out[m * N + n0 + pos[0]] = bfloat(result[i]);
}
