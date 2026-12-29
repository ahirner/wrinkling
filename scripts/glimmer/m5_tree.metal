// One SIMD group handles 16 query heads sharing a KV head, for one token
// and one partition of the sequence. Each lane holds two rows of four scores.
const uint lane = thread_index_in_simdgroup;
const uint row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
const uint col = (((lane >> 2) & 2) | (lane & 1)) * 4;
const uint block = threadgroup_position_in_grid.x;
const uint token = threadgroup_position_in_grid.y & 15;
const uint group = threadgroup_position_in_grid.y >> 4;
const uint count = paths[token * 17];
const uint prefix = k_shape[2] - 16;
const uint length = min(uint(WINDOW), prefix + count);
const uint base = prefix + count - length;

constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
matmul2d<matmul2d_descriptor(16, 16, 32, false, true, false, mode), execution_simdgroup> dot_op;
matmul2d<matmul2d_descriptor(16, 32, 16, false, false, false, mode), execution_simdgroup> mix_op;
auto Q = dot_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto K = dot_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto S = dot_op.get_destination_cooperative_tensor<
    remove_addrspace_t<decltype(Q)>, remove_addrspace_t<decltype(K)>, float>();
auto P = mix_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto residual = mix_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto V = mix_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto R = mix_op.get_destination_cooperative_tensor<
    remove_addrspace_t<decltype(P)>, remove_addrspace_t<decltype(V)>, float>();

float4 output[8][2] = {};
float2 peak = float2(-1e30f), denom = float2(0);
bfloat4 queries[8][2];
#pragma clang loop unroll(full)
for (ushort t = 0; t < 8; ++t) {
    for (ushort h = 0; h < 2; ++h) {
        uint head = group * 16 + row + h * 8;
        queries[t][h] = *reinterpret_cast<device const bfloat4*>(
            q + head * q_strides[1] + token * q_strides[2] + t * 16 + col);
    }
}
for (uint i = 16 * block; i < length; i += 16 * PARTS) {
    // Traverse the prefix and then the path in chronological order. Changing
    // sibling slots must leave both the selected rows and reduction order intact.
    uint kv[2];
    for (ushort h = 0; h < 2; ++h) {
        uint pos = base + i + row + h * 8;
        kv[h] = pos < prefix ? pos : prefix + paths[token * 17 + 1 + min(pos - prefix, count - 1)];
    }
    for (ushort z = 0; z < 8; ++z) S[z] = 0.f;
    #pragma clang loop unroll(full)
    for (ushort t = 0; t < 8; t += 2) {
        for (ushort j = 0; j < 2; ++j) {
            uint feature = (t + j) * 16 + col;
            for (ushort h = 0; h < 2; ++h) {
                bfloat4 key = *reinterpret_cast<device const bfloat4*>(
                    k + group * k_strides[1] + kv[h] * k_strides[2] + feature);
                for (ushort z = 0; z < 4; ++z) {
                    Q[8 * j + h * 4 + z] = queries[t + j][h][z];
                    K[8 * j + h * 4 + z] = key[z];
                }
            }
        }
        dot_op.run(Q, K, S);
    }

    float2 rescale;
    for (ushort h = 0; h < 2; ++h) {
        float4 scores;
        for (ushort z = 0; z < 4; ++z) {
            scores[z] = i + col + z < length ? S[h * 4 + z] * rsqrt(128.f) : -1e30f;
        }
        float top = max(peak[h], max(max(scores.x, scores.y), max(scores.z, scores.w)));
        top = max(top, simd_shuffle_xor(top, 1));
        top = max(top, simd_shuffle_xor(top, 8));
        float4 w = fast::exp(scores - top);
        float mass = w.x + w.y + w.z + w.w;
        mass += simd_shuffle_xor(mass, 1);
        mass += simd_shuffle_xor(mass, 8);
        rescale[h] = fast::exp(peak[h] - top);
        denom[h] = denom[h] * rescale[h] + mass;
        peak[h] = top;
        // A second BF16 product recovers the rounding error in the softmax weights.
        for (ushort z = 0; z < 4; ++z) {
            bfloat rounded = bfloat(w[z]);
            P[h * 4 + z] = rounded;
            residual[h * 4 + z] = bfloat(w[z] - float(rounded));
        }
    }

    #pragma clang loop unroll(full)
    for (ushort t = 0; t < 8; t += 2) {
        for (ushort j = 0; j < 2; ++j) {
            for (ushort h = 0; h < 2; ++h) {
                bfloat4 value = *reinterpret_cast<device const bfloat4*>(
                    v + group * v_strides[1] + kv[h] * v_strides[2] + (t + j) * 16 + col);
                float4 acc = output[t + j][h] * rescale[h];
                for (ushort z = 0; z < 4; ++z) {
                    V[8 * j + h * 4 + z] = value[z];
                    R[8 * j + h * 4 + z] = acc[z];
                }
            }
        }
        mix_op.run(P, V, R);
        mix_op.run(residual, V, R);
        for (ushort j = 0; j < 2; ++j)
            for (ushort h = 0; h < 2; ++h)
                for (ushort z = 0; z < 4; ++z)
                    output[t + j][h][z] = R[8 * j + h * 4 + z];
    }
}
for (ushort h = 0; h < 2; ++h) {
    uint dest = ((group * 16 + row + h * 8) * 16 + token) * PARTS + block;
    if (col == 0) reinterpret_cast<device float2*>(stats)[dest] = float2(peak[h], denom[h]);
    for (ushort t = 0; t < 8; ++t)
        *reinterpret_cast<device float4*>(partial + dest * 128 + t * 16 + col) = output[t][h];
}
