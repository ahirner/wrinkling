// Merge the partitions of a single query head using their local softmax maxima.
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x;
float2 local_stats = lane < PARTS ? reinterpret_cast<device const float2*>(stats)[row * PARTS + lane]
                                  : float2(-1e30f, 0.f);
float peak = simd_max(local_stats.x);
float weight = fast::exp(local_stats.x - peak);
float total = simd_sum(weight * local_stats.y);
float4 acc = 0;
#pragma clang loop unroll(full)
for (ushort b = 0; b < PARTS; ++b) {
    float4 value = reinterpret_cast<device const float4*>(partial)[(row * PARTS + b) * 32 + lane];
    acc += simd_shuffle(weight, b) * value;
}
reinterpret_cast<device bfloat4*>(out)[row * 32 + lane] = bfloat4(acc / total);
