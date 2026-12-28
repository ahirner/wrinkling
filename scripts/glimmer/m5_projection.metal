#pragma clang fp contract(off) reassociate(off)
const uint lane = thread_index_in_simdgroup;
// Each M5 SIMD group computes 16 rows by 16 output channels.
// Each lane owns two groups of four outputs in the cooperative tensor.
const uint row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
const uint col = (lane & 8) / 2 + (lane & 1) * 2;
const uint n0 = (thread_position_in_grid.x / 32) * 16;
const uint split = threadgroup_position_in_grid.y;
constexpr uint groups = K / 256, span = groups / SPLITS;
matmul2d<matmul2d_descriptor(16, 16, 32, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> op;
auto a = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto b = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto c = op.get_destination_cooperative_tensor<
    remove_addrspace_t<decltype(a)>, remove_addrspace_t<decltype(b)>, int>();

float sums[8] = {};
// Keep the export's 256-element groups, split points and FP32 accumulation order.
for (uint g = split * span; g < (split + 1) * span; ++g) {
    for (ushort i = 0; i < 8; ++i) c[i] = 0;
    #pragma clang loop unroll(full)
    for (ushort tile = 0; tile < 8; ++tile) {
        uint index = g * 256 + (tile / 4) * 128 + col * 16 + (tile % 4) * 8;
        #pragma clang loop unroll(full)
        for (ushort h = 0; h < 2; ++h) {
            uint word = reinterpret_cast<device const uint*>(wpt)[
                ((n0 + row + h * 8) * K + index) / 8];
            uint2 packed = reinterpret_cast<device const uint2*>(xq)[((row + h * 8) * K + index) / 8];
            for (ushort i = 0; i < 8; ++i) {
                uint loc = (i / 4) * 8 + h * 4 + i % 4;
                a[loc] = char((word >> (4 * i)) & 15u) - 8;
                b[loc] = char(packed[i / 4] >> (8 * (i % 4)));
            }
        }
        op.run(a, b, c);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 8; ++i) {
        uint m = col * 2 + (i & 3);
        uint n = n0 + row + (i & 4) * 2;
        float xs = xsq[m * groups + g];
        // Restore the unsigned INT4 dot product after centering the weights.
        float dot = float(c[i]) + 8.0f * xs;
        sums[i] += (dot + xs * float(off[g * N + n])) * float(sc[g * N + n]);
    }
}

for (ushort i = 0; i < 8; ++i) {
    uint m = col * 2 + (i & 3);
    uint n = n0 + row + (i & 4) * 2;
#if SPLITS == 1
    out[m * N + n] = bfloat(sums[i] * float(sx[m]));
#else
    part[(split * 16 + m) * N + n] = sums[i];
#endif
}
