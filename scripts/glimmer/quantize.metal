// INT4 packing follows ExecuTorch. See int8_prefill.LICENSE for the upstream notices.
// One SIMD group fits 256 BF16 activations to a shared scale.
const int group = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
if (group >= K / 256) return;
const int lane = thread_index_in_simdgroup;
const int row = threadgroup_position_in_grid.y;
const int start = row * (K / 4) + group * 64 + lane;
const device bfloat4* src = (device const bfloat4*)x;
float4 v[2];
float peak = 0;
for (int i = 0; i < 2; ++i) {
    v[i] = row < x_shape[1] ? float4(src[start + i * 32]) : float4(0);
    float4 a = abs(v[i]);
    peak = max(peak, max(max(a.x, a.y), max(a.z, a.w)));
}
float gain = 127.f / max(simd_max(peak), 0x1p-24f);
float total = 0, numerator = 0, denominator = 0;
for (int i = 0; i < 2; ++i) {
    float4 q = clamp(rint(v[i] * gain), -127.f, 127.f);
    total += dot(q, float4(1));
    numerator += dot(q, v[i]);
    denominator += dot(q, q);

    // Pack even then odd columns so each lane can unpack INT4 with two masks.
    char4 a = char4(q);
    char4 b = as_type<char4>(simd_shuffle_xor(as_type<uint>(a), ushort(1)));
    ((device char4*)packed)[start + i * 32] = (lane & 1)
        ? char4(b.y, b.w, a.y, a.w) : char4(a.x, a.z, b.x, b.z);
}
total = simd_sum(total);
numerator = simd_sum(numerator);
denominator = simd_sum(denominator);
if (lane == 0) {
    int index = group * threadgroups_per_grid.y + row;
    scales[index] = numerator / max(denominator, 1.f);
    sums[index] = short(total);
}
