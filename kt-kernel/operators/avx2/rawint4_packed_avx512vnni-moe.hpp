/**
 * @Description  : AVX-512-VNNI PACKED RAWINT4 MoE operator (Kimi native INT4 layout)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Memory-bandwidth-optimized variant of rawint4_avxvnni-moe.hpp.
 *
 * The original AVX-VNNI-256 RAWINT4 backend (a) requires the VEX AVX-VNNI ISA
 * (avx_vnni), which the deployment CPU (AMD EPYC 9V84 / Zen4 Genoa) does NOT
 * expose -- it has avx512_vnni (EVEX) but not avx_vnni, so _mm256_dpbusd_avx_*
 * is an illegal instruction here -- and (b) pre-expands the packed int4 weights
 * into int8 [N, K] *at load time*, so at inference it streams 1 byte/weight from
 * DRAM, exactly as many bytes as FP8. On single-stream decode the CPU-expert
 * window is MEMORY-BANDWIDTH-BOUND (measured ~140-220 GB/s in-window vs ~170 GB/s
 * achievable on this VM), so that expansion throws away the whole point of int4.
 *
 * This backend fixes both: it uses AVX-512 VNNI (EVEX, 256-bit ops via AVX512VL,
 * which the CPU supports), and it keeps the weights PACKED at 4-bit in DRAM
 * (0.5 byte/weight), unpacking each byte's two nibbles into signed int8
 * *in-register* immediately before VPDPBUSD. Halving the weight bytes ~halves the
 * memory-bound window. The extra unpack ALU ops are free because the window is
 * memory-bound, not compute-bound.
 *
 * Source layout (identical to rawint4-moe.hpp / rawint4_avxvnni-moe.hpp):
 *   weights [N, K/2] uint8  (two signed int4 values per byte, value = nibble - 8,
 *                            low nibble = even k, high nibble = odd k)
 *   scales  [N, K/group_size] bf16
 *
 * W4A8: weights are 4-bit; activations are quantized on the fly to group-wise
 * int8 (biased to uint8 for dpbusd). dpbusd does the group-wise inner product,
 * followed by the +128 activation-offset compensation (128 * weight_sum) and a
 * rescale by (a_scale * w_scale). The activation path is byte-for-byte identical
 * to the original kernel -- all the memory win is on the weight side.
 *
 * 256-bit EVEX (not 512) is intentional: the window is memory-bound so SIMD width
 * gives no compute gain (Zen4 double-pumps AVX-512 anyway), and the 256-bit
 * nibble deinterleave stays within 128-bit lanes (no cross-lane permute), keeping
 * it simple and obviously correct. A 512-bit variant is a future front-end-relief
 * bonus only.
 **/
#ifndef CPUINFER_OPERATOR_AVX2_RAW_INT4_PACKED_AVX512_MOE_H
#define CPUINFER_OPERATOR_AVX2_RAW_INT4_PACKED_AVX512_MOE_H

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "../../cpu_backend/cpu_expert_profile.h"
#include "avx2_bf16_utils.hpp"
#include "moe_base.hpp"

#if defined(__GNUC__) || defined(__clang__)
// 256-bit dpbusd uses the EVEX encoding gated by AVX512VL+AVX512VNNI; AVX512BW is
// needed for the byte ops in the nibble unpack. The target attribute lets these
// functions compile even in an AVX2-only ("portable") build; runtime use is gated
// by __builtin_cpu_supports in derived_init().
#define KT_AVX512_RAWINT4_PACKED_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#else
#define KT_AVX512_RAWINT4_PACKED_TARGET
#endif

namespace avx512_rawint4_packed {

static constexpr int MAX_SUPPORTED_GROUP_SIZE = 256;

KT_AVX512_RAWINT4_PACKED_TARGET
static inline int hsum_epi32_avx2(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i sum = _mm_add_epi32(lo, hi);
  sum = _mm_hadd_epi32(sum, sum);
  sum = _mm_hadd_epi32(sum, sum);
  return _mm_cvtsi128_si32(sum);
}

// Quantize one activation group to biased uint8 for dpbusd.
// Returns the activation scale. A return value of 0 means the group is all zero.
// (Identical to the non-packed backend -- the activation path is not touched.)
KT_AVX512_RAWINT4_PACKED_TARGET
static inline float quantize_activation_group_u8(const ggml_bf16_t* src, int group_size, uint8_t* dst) {
  float absmax = 0.0f;

  for (int i = 0; i < group_size; ++i) {
    absmax = std::max(absmax, std::fabs(GGML_BF16_TO_FP32(src[i])));
  }

  if (absmax <= std::numeric_limits<float>::min()) {
    std::memset(dst, 0x80, (size_t)group_size);
    return 0.0f;
  }

  const float scale = absmax / 127.0f;
  const float inv_scale = 1.0f / scale;
  for (int i = 0; i < group_size; ++i) {
    int q = (int)std::lrint(GGML_BF16_TO_FP32(src[i]) * inv_scale);
    q = std::clamp(q, -127, 127);
    dst[i] = (uint8_t)(((uint8_t)(int8_t)q) ^ 0x80);
  }
  return scale;
}

// Unpack 16 packed bytes (32 nibbles) into a 256-bit vector of 32 signed int8
// weights in K-contiguous order [k0,k1,...,k31].
//   lo nibble = even k, hi nibble = odd k  ->  interleave(lo, hi) = [k0,k1,k2,...]
// The unpacklo/unpackhi stay within 128-bit lanes, so set_m128i(w1, w0) yields
// [k0..k15 | k16..k31] -- exactly the K-contiguous order of the activation lane,
// which is all VPDPBUSD needs (it horizontally sums the whole group anyway).
//
// W4AFP8 stores TWO'S-COMPLEMENT signed int4 (verified against the coherent GPU
// cutlass path: value = nibble>=8 ? nibble-16 : nibble), NOT offset-binary. That
// equals (nibble XOR 8) - 8, so we XOR the nibble with 8 before subtracting 8.
KT_AVX512_RAWINT4_PACKED_TARGET
static inline __m256i unpack_int4_chunk(const uint8_t* w_packed, __m128i mask0f, __m256i eight) {
  const __m128i pk = _mm_loadu_si128((const __m128i*)w_packed);     // 16 bytes = 32 nibbles
  const __m128i lo = _mm_and_si128(pk, mask0f);                     // low nibbles  -> k0,k2,...,k30
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(pk, 4), mask0f);  // high nibbles -> k1,k3,...,k31
  const __m128i w0 = _mm_unpacklo_epi8(lo, hi);                     // [k0..k15]
  const __m128i w1 = _mm_unpackhi_epi8(lo, hi);                     // [k16..k31]
  const __m256i w = _mm256_set_m128i(w1, w0);                       // [k0..k31] in 0..15
  return _mm256_sub_epi8(_mm256_xor_si256(w, eight), eight);        // (n^8)-8 -> two's-comp -8..7
}

struct GemmKernelAVX512RawInt4Packed {
  using dt = ggml_bf16_t;
  using output_t = float;
  static constexpr int M_STEP = 1;
  static constexpr int N_STEP = 8;
  static constexpr int K_STEP = 8;
  static constexpr int N_BLOCK = 64;
  static constexpr int K_BLOCK = 128;
  static constexpr double ELEMENT_SIZE = 0.5;

  static void config() {}

  static int recommended_nth(int n) { return std::max(1, n / N_BLOCK); }

  static std::pair<int, int> split_range_n(int n, int ith, int nth) { return avx2::split_range(n, ith, nth); }

  struct BufferA {
    ggml_bf16_t* data = nullptr;
    uint8_t* quantized = nullptr;
    float* quant_scales = nullptr;
    size_t max_m = 0;
    size_t k = 0;
    int group_size = 0;
    int num_groups = 0;

    BufferA() = default;
    BufferA(size_t m, size_t k_, int group_size_, void* ptr)
        : max_m(m), k(k_), group_size(group_size_), num_groups((int)k_ / group_size_) {
      set_data(ptr);
    }

    static size_t required_size(size_t m, size_t k, int group_size) {
      const size_t bf16_bytes = m * k * sizeof(ggml_bf16_t);
      const size_t quant_bytes = m * k * sizeof(uint8_t);
      const size_t scale_bytes = m * (k / group_size) * sizeof(float);
      return bf16_bytes + quant_bytes + scale_bytes + 128;
    }

    void set_data(void* ptr) {
      data = (ggml_bf16_t*)ptr;
      if (ptr == nullptr) {
        quantized = nullptr;
        quant_scales = nullptr;
        return;
      }
      uintptr_t cursor = (uintptr_t)ptr + max_m * k * sizeof(ggml_bf16_t);
      cursor = (cursor + 63) & ~(uintptr_t)63;
      quantized = (uint8_t*)cursor;
      cursor += max_m * k * sizeof(uint8_t);
      cursor = (cursor + 63) & ~(uintptr_t)63;
      quant_scales = (float*)cursor;
    }

    void from_mat(int m, const ggml_bf16_t* src, int ith, int nth) {
      if (ith == 0 && nth == 1) {
        std::memcpy(data, src, (size_t)m * k * sizeof(ggml_bf16_t));
      } else {
        auto [m_start, m_end] = avx2::split_range(m, ith, nth);
        std::memcpy(data + m_start * k, src + m_start * k, (size_t)(m_end - m_start) * k * sizeof(ggml_bf16_t));
      }

      if (kt_cpu_expert_opt_enabled("prequant")) {
        const auto quant_start = KTCpuExpertProfile::enabled() ? KTCpuExpertProfile::now_ns() : 0;
        auto [m_start, m_end] = avx2::split_range(m, ith, nth);
        for (int mi = m_start; mi < m_end; ++mi) {
          const ggml_bf16_t* row = data + (size_t)mi * k;
          uint8_t* qrow = quantized + (size_t)mi * k;
          float* srow = quant_scales + (size_t)mi * num_groups;
          for (int g = 0; g < num_groups; ++g) {
            const int k_base = g * group_size;
            srow[g] = quantize_activation_group_u8(row + k_base, group_size, qrow + k_base);
          }
        }
        if (quant_start) {
          KTCpuExpertProfile::add(KTCpuExpertProfile::activation_quant_ns,
                                  KTCpuExpertProfile::now_ns() - quant_start);
        }
      }
    }
  };

  struct BufferB {
    // THE fix vs rawint4_avxvnni-moe.hpp: weights STAY packed at 4-bit in DRAM.
    uint8_t* qweight_packed = nullptr;  // [N, K/2] uint8 (low nibble = even k, high nibble = odd k)
    float* scales = nullptr;            // [N, num_groups] float32 (converted from bf16)
    int16_t* weight_sums = nullptr;     // [N, num_groups] per-group sum of unpacked signed int8 weights
    int n = 0;
    int k = 0;
    int group_size = 128;
    int num_groups = 0;

    BufferB() = default;
    BufferB(size_t n_, size_t k_, int gs, void* ptr) : n((int)n_), k((int)k_), group_size(gs) {
      if (group_size <= 0 || (group_size % 32) != 0) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size to be a positive multiple of 32");
      }
      if (group_size > MAX_SUPPORTED_GROUP_SIZE) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size <= 256");
      }
      if ((k % 8) != 0 || (k % group_size) != 0) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires k to be divisible by both 8 and group_size");
      }
      num_groups = k / group_size;
      qweight_packed = (uint8_t*)ptr;
      scales = (float*)((uint8_t*)ptr + ((size_t)k / 2) * n * sizeof(uint8_t));
      weight_sums = (int16_t*)((uint8_t*)scales + (size_t)num_groups * n * sizeof(float));
    }

    // Scale-only allocation: qweight_packed points to external (mmap'd) packed weight
    // data set later in load_weights(); only scales + weight_sums are owned here. This
    // is the natural zero-copy path for a packed kernel (we keep weights packed anyway).
    BufferB(int n_, int k_, int gs, void* sums_scale_ptr, std::nullptr_t /*scale_only*/)
        : qweight_packed(nullptr), n(n_), k(k_), group_size(gs) {
      if (group_size <= 0 || (group_size % 32) != 0) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size to be a positive multiple of 32");
      }
      if (group_size > MAX_SUPPORTED_GROUP_SIZE) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size <= 256");
      }
      if ((k % 8) != 0 || (k % group_size) != 0) {
        throw std::runtime_error("AVX-512 PACKED RAWINT4 requires k to be divisible by both 8 and group_size");
      }
      num_groups = k / group_size;
      scales = (float*)sums_scale_ptr;
      weight_sums = (int16_t*)((uint8_t*)scales + (size_t)num_groups * n * sizeof(float));
    }

    static size_t required_size(size_t n, size_t k, int gs) {
      const size_t num_groups = k / gs;
      // ~half the weight term vs the expanded kernel: (k/2)*n instead of k*n.
      return (k / 2) * n * sizeof(uint8_t) + num_groups * n * sizeof(float) + num_groups * n * sizeof(int16_t);
    }

    // Scale-only size: float32 scales + int16 weight_sums (packed weights live externally).
    static size_t required_size_scale_only(size_t n, size_t k, int gs) {
      const size_t num_groups = k / gs;
      return num_groups * n * sizeof(float) + num_groups * n * sizeof(int16_t);
    }

    // Per-expert (zero-copy) finalize: qweight_packed must already point at the external
    // packed data. Convert bf16 group scales -> float32 and compute int16 weight_sums
    // directly from the packed nibbles. Runs over all N rows (one task per expert).
    void finalize_external(const ggml_bf16_t* src_scales) {
      convert_or_copy(scales, src_scales, (size_t)n * num_groups);
      const size_t row_bytes = (size_t)k / 2;
      for (int ni = 0; ni < n; ++ni) {
        const uint8_t* src_row = qweight_packed + (size_t)ni * row_bytes;
        int16_t* dst_ws_row = weight_sums + (size_t)ni * num_groups;
        for (int g = 0; g < num_groups; ++g) {
          const int byte_base = (g * group_size) / 2;
          int sum = 0;
          for (int bi = 0; bi < group_size / 2; ++bi) {
            const uint8_t packed = src_row[byte_base + bi];
            sum += ((int)(packed & 0x0F) - 8) + ((int)((packed >> 4) & 0x0F) - 8);
          }
          dst_ws_row[g] = (int16_t)sum;
        }
      }
    }

    // Keep packed RAWINT4 weights [n_len, k/2] PACKED (just memcpy the rows), convert
    // bf16 scales [n_len, num_groups] to float32, and compute int16 weight_sums
    // [n_len, num_groups] directly from the packed nibbles (no int8 expansion).
    void from_raw_mat(const uint8_t* src_packed, const ggml_bf16_t* src_scales, int ith, int nth) {
      if (qweight_packed == nullptr) return;  // scale-only mode: handled by finalize_external()
      auto [n_start, n_end] = avx2::split_range(n, ith, nth);
      const size_t row_bytes = (size_t)k / 2;

      for (int ni = n_start; ni < n_end; ++ni) {
        const uint8_t* src_row = src_packed + (size_t)ni * row_bytes;
        uint8_t* dst_row = qweight_packed + (size_t)ni * row_bytes;
        const ggml_bf16_t* src_sc_row = src_scales + (size_t)ni * num_groups;
        float* dst_sc_row = scales + (size_t)ni * num_groups;
        int16_t* dst_ws_row = weight_sums + (size_t)ni * num_groups;

        // Keep weights packed.
        std::memcpy(dst_row, src_row, row_bytes);

        for (int g = 0; g < num_groups; ++g) {
          const int k_base = g * group_size;
          int sum = 0;
          for (int kk = 0; kk < group_size; kk += 2) {
            const uint8_t packed = src_row[(k_base + kk) / 2];
            const int n0 = packed & 0x0F;               // even k nibble
            const int n1 = (packed >> 4) & 0x0F;        // odd k nibble
            sum += (n0 >= 8 ? n0 - 16 : n0) + (n1 >= 8 ? n1 - 16 : n1);  // two's-complement
          }
          dst_ws_row[g] = (int16_t)sum;
          dst_sc_row[g] = GGML_BF16_TO_FP32(src_sc_row[g]);
        }
      }
    }
  };

  struct BufferC {
    float* data = nullptr;
    size_t max_m = 0;
    size_t n = 0;

    BufferC() = default;
    BufferC(size_t m, size_t n_, void* ptr) : data((float*)ptr), max_m(m), n(n_) {}

    static size_t required_size(size_t m, size_t n) { return m * n * sizeof(float); }

    void set_data(void* ptr) { data = (float*)ptr; }

    void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
      auto [n_start, n_end] = avx2::split_range((int)n, ith, nth);
      for (int mi = 0; mi < m; ++mi) {
        float* src_row = data + mi * n;
        ggml_bf16_t* dst_row = dst + mi * n;
        int j = n_start;
        for (; j + 8 <= n_end; j += 8) {
          avx2::store_fp32_to_bf16(dst_row + j, _mm256_loadu_ps(src_row + j));
        }
        for (; j < n_end; ++j) {
          dst_row[j] = GGML_FP32_TO_BF16(src_row[j]);
        }
      }
    }
  };
};

KT_AVX512_RAWINT4_PACKED_TARGET
static inline void gemm_rawint4_packed_avx512(int m, int n, int k, GemmKernelAVX512RawInt4Packed::BufferA& a,
                                              GemmKernelAVX512RawInt4Packed::BufferB& b,
                                              GemmKernelAVX512RawInt4Packed::BufferC& c, int ith, int nth) {
  const auto gemm_start = KTCpuExpertProfile::enabled() ? KTCpuExpertProfile::now_ns() : 0;
  unsigned long long quant_ns = 0;
  (void)k;
  auto [n_start, n_end] = avx2::split_range(n, ith, nth);
  const int group_size = b.group_size;
  const int num_groups = b.num_groups;
  const size_t row_bytes = (size_t)b.k / 2;

  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i eight = _mm256_set1_epi8(8);

  alignas(32) std::array<uint8_t, MAX_SUPPORTED_GROUP_SIZE> a_u8{};

  for (int mi = 0; mi < m; ++mi) {
    const ggml_bf16_t* a_row = a.data + (size_t)mi * a.k;
    float* c_row = c.data + (size_t)mi * n;
    std::fill(c_row + n_start, c_row + n_end, 0.0f);

    for (int g = 0; g < num_groups; ++g) {
      const int k_base = g * group_size;
      const uint8_t* a_group;
      float a_scale;
      if (kt_cpu_expert_opt_enabled("prequant")) {
        a_group = a.quantized + (size_t)mi * a.k + k_base;
        a_scale = a.quant_scales[(size_t)mi * num_groups + g];
      } else {
        const auto quant_start = gemm_start ? KTCpuExpertProfile::now_ns() : 0;
        a_scale = quantize_activation_group_u8(a_row + k_base, group_size, a_u8.data());
        if (quant_start) quant_ns += KTCpuExpertProfile::now_ns() - quant_start;
        a_group = a_u8.data();
      }
      if (a_scale == 0.0f) {
        continue;
      }

      for (int ni = n_start; ni < n_end; ++ni) {
        __m256i acc = _mm256_setzero_si256();
        // Packed weight row for output n, starting at this group (k_base/2 bytes in).
        const uint8_t* w_col = b.qweight_packed + (size_t)ni * row_bytes + (size_t)(k_base / 2);
        for (int kk = 0; kk < group_size; kk += 32) {
          const __m256i a_vec = _mm256_load_si256((const __m256i*)(a_group + kk));
          const __m256i w_vec = unpack_int4_chunk(w_col + (kk / 2), mask0f, eight);
          acc = _mm256_dpbusd_epi32(acc, a_vec, w_vec);
        }

        const int dot = hsum_epi32_avx2(acc) - 128 * (int)b.weight_sums[(size_t)ni * num_groups + g];
        c_row[ni] += (float)dot * a_scale * b.scales[(size_t)ni * num_groups + g];
      }
    }
  }
  if (gemm_start) {
    KTCpuExpertProfile::add(KTCpuExpertProfile::activation_quant_ns, quant_ns);
    KTCpuExpertProfile::add(KTCpuExpertProfile::gemm_ns, KTCpuExpertProfile::now_ns() - gemm_start);
  }
}

}  // namespace avx512_rawint4_packed

template <class T = avx512_rawint4_packed::GemmKernelAVX512RawInt4Packed>
class AVX512_RAW_INT4_PACKED_MOE_TP : public AVX2_MOE_BASE<T, AVX512_RAW_INT4_PACKED_MOE_TP<T>> {
  using Base = AVX2_MOE_BASE<T, AVX512_RAW_INT4_PACKED_MOE_TP<T>>;
  using Base::config_;
  using Base::down_ba_;
  using Base::down_bb_;
  using Base::down_bc_;
  using Base::gate_bb_;
  using Base::gate_bc_;
  using Base::gate_up_ba_;
  using Base::m_local_num_;
  using Base::tp_part_idx;
  using Base::up_bb_;
  using Base::up_bc_;

 public:
  using typename Base::input_t;
  using typename Base::output_t;

  AVX512_RAW_INT4_PACKED_MOE_TP() = default;
  AVX512_RAW_INT4_PACKED_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {}

  void derived_init() {
#if defined(__GNUC__) || defined(__clang__)
    if (!__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vl")) {
      throw std::runtime_error(
          "AVX-512-VNNI PACKED RAWINT4 backend requires CPU support for avx512f/bw/vl/vnni");
    }
#endif
    auto& qc = config_.quant_config;
    if (qc.group_size == 0 || (qc.group_size % 32) != 0) {
      throw std::runtime_error("AVX-512-VNNI PACKED RAWINT4 requires group_size to be a positive multiple of 32");
    }
    if (qc.group_size > avx512_rawint4_packed::MAX_SUPPORTED_GROUP_SIZE) {
      throw std::runtime_error("AVX-512-VNNI PACKED RAWINT4 requires group_size <= 256");
    }
    if (qc.zero_point) {
      throw std::runtime_error("AVX-512-VNNI PACKED RAWINT4 only supports signed INT4 without zero point");
    }
    printf("Created AVX512_RAW_INT4_PACKED_MOE_TP %d at numa %d (group_size=%d)\n", tp_part_idx,
           numa_node_of_cpu(sched_getcpu()), qc.group_size);
  }

  ~AVX512_RAW_INT4_PACKED_MOE_TP() = default;

  size_t buffer_a_required_size_impl(size_t m, size_t k) const {
    return T::BufferA::required_size(m, k, config_.quant_config.group_size);
  }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    return T::BufferB::required_size(n, k, config_.quant_config.group_size);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    return std::make_shared<typename T::BufferB>(n, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename T::BufferC>(m, n, data);
  }

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    int m = m_local_num_[expert_idx];
    auto& ba = gate_up_ba_[expert_idx];
    auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
    auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
    avx512_rawint4_packed::gemm_rawint4_packed_avx512(m, config_.intermediate_size, config_.hidden_size, *ba, *bb, *bc,
                                                      ith, nth);
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    int m = m_local_num_[expert_idx];
    avx512_rawint4_packed::gemm_rawint4_packed_avx512(m, config_.hidden_size, config_.intermediate_size,
                                                      *down_ba_[expert_idx], *down_bb_[expert_idx],
                                                      *down_bc_[expert_idx], ith, nth);
  }

  void load_weights() {
    int group_size = config_.quant_config.group_size;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config_.physical_to_logical_map;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    // Inner load always consumes a TP-sliced flat buffer (built by TP_MOE::load_weights from
    // either flat or per-expert sources). Weights are copied + nibbles re-summed in from_raw_mat.
    if (config_.gate_proj == nullptr || config_.gate_scale == nullptr) {
      throw std::runtime_error("AVX-512 PACKED RAWINT4 MoE requires flat packed weight and bf16 scale pointers");
    }

    // Gate/Up: source per expert is packed int4 [N_tp, K/2] uint8 + bf16 scales [N_tp, K/gs].
    {
      int nth = T::recommended_nth(config_.intermediate_size);
      pool->do_work_stealing_job(
          nth * config_.expert_num, nullptr,
          [this, nth, physical_to_logical_map, group_size](int task_id) {
            uint64_t expert_idx = task_id / nth;
            if (config_.should_skip_expert(expert_idx)) return;
            uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
            int ith = task_id % nth;

            const size_t weight_bytes_per_expert = ((size_t)config_.intermediate_size * config_.hidden_size) / 2;
            const size_t scale_elems_per_expert =
                (size_t)config_.intermediate_size * (config_.hidden_size / group_size);

            const uint8_t* gate_src = (const uint8_t*)config_.gate_proj + logical * weight_bytes_per_expert;
            const uint8_t* up_src = (const uint8_t*)config_.up_proj + logical * weight_bytes_per_expert;
            const ggml_bf16_t* gate_sc_src = (const ggml_bf16_t*)config_.gate_scale + logical * scale_elems_per_expert;
            const ggml_bf16_t* up_sc_src = (const ggml_bf16_t*)config_.up_scale + logical * scale_elems_per_expert;

            gate_bb_[expert_idx]->from_raw_mat(gate_src, gate_sc_src, ith, nth);
            up_bb_[expert_idx]->from_raw_mat(up_src, up_sc_src, ith, nth);
          },
          nullptr);
    }

    // Down: source per expert is packed int4 [hidden_size, intermediate_size_tp/2] uint8
    //       + bf16 scales [hidden_size, intermediate_size_tp/gs].
    {
      int nth = T::recommended_nth(config_.hidden_size);
      pool->do_work_stealing_job(
          nth * config_.expert_num, nullptr,
          [this, nth, physical_to_logical_map, group_size](int task_id) {
            uint64_t expert_idx = task_id / nth;
            if (config_.should_skip_expert(expert_idx)) return;
            uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
            int ith = task_id % nth;

            const size_t weight_bytes_per_expert = ((size_t)config_.hidden_size * config_.intermediate_size) / 2;
            const size_t scale_elems_per_expert =
                (size_t)config_.hidden_size * (config_.intermediate_size / group_size);

            const uint8_t* down_src = (const uint8_t*)config_.down_proj + logical * weight_bytes_per_expert;
            const ggml_bf16_t* down_sc_src = (const ggml_bf16_t*)config_.down_scale + logical * scale_elems_per_expert;

            down_bb_[expert_idx]->from_raw_mat(down_src, down_sc_src, ith, nth);
          },
          nullptr);
    }
  }

  static inline void fp32_to_bf16(ggml_bf16_t* dst, const float* src, size_t count) {
    convert_or_copy(dst, src, count);
  }

  // Three-tier expert store: stage ONE expert whose TP slice has already been
  // gathered by the caller. Same work as the per-expert body of load_weights()
  // above, minus the flat-buffer indexing — from_raw_mat copies the packed
  // nibbles verbatim, converts the bf16 group scales to fp32, and recomputes
  // the int16 weight_sums. Callable on a live layer between decode steps; the
  // expert must be masked out (skipped) while this runs.
  void load_one_expert(int expert_idx, const uint8_t* gate_src, const ggml_bf16_t* gate_scale_src,
                       const uint8_t* up_src, const ggml_bf16_t* up_scale_src, const uint8_t* down_src,
                       const ggml_bf16_t* down_scale_src, int ith, int nth) {
    if (expert_idx < 0 || expert_idx >= config_.expert_num) return;
    gate_bb_[expert_idx]->from_raw_mat(gate_src, gate_scale_src, ith, nth);
    up_bb_[expert_idx]->from_raw_mat(up_src, up_scale_src, ith, nth);
    down_bb_[expert_idx]->from_raw_mat(down_src, down_scale_src, ith, nth);
  }

  // Expose this TP partition's per-expert store addresses so a GPU-side gather
  // can read the packed bytes IN PLACE, with no host-side staging copy. The
  // flat `tpc.gate_proj` arrays built in load_weights() are temporaries and are
  // deleted once the per-expert BufferBs are filled, so the persistent store is
  // one allocation per expert per projection — the streaming path therefore
  // needs a pointer TABLE, not a base+stride. Order matches expert_store_bytes:
  //   {gate_w, gate_s, up_w, up_s, down_w, down_s}
  // Weights are [N, K/2] packed int4; scales are fp32 [N, K/group_size].
  // Returns empty for a GPU-tier expert, which is never staged on the CPU.
  // Origin: expert-streaming-hybrid (Stage C in-graph UVA gather).
  std::vector<uintptr_t> expert_host_ptrs(int expert_id) const {
    if (expert_id < 0 || expert_id >= config_.expert_num || gate_bb_[expert_id] == nullptr ||
        up_bb_[expert_id] == nullptr || down_bb_[expert_id] == nullptr) {
      return {};
    }
    return {(uintptr_t)gate_bb_[expert_id]->qweight_packed, (uintptr_t)gate_bb_[expert_id]->scales,
            (uintptr_t)up_bb_[expert_id]->qweight_packed,   (uintptr_t)up_bb_[expert_id]->scales,
            (uintptr_t)down_bb_[expert_id]->qweight_packed, (uintptr_t)down_bb_[expert_id]->scales};
  }

  // The same six regions expressed as OFFSETS into this partition's shared
  // segment. A reader in another process maps the segment at its own address,
  // so pointers are useless to it; offsets are not. Empty when KT_STORE_SHM is
  // off, which is the signal that only same-process gathers are possible.
  std::vector<size_t> expert_host_offsets(int expert_id) const {
    auto ptrs = expert_host_ptrs(expert_id);
    std::vector<size_t> out;
    void* base = this->store_shm_base();
    if (ptrs.empty() || base == nullptr) return out;
    const uintptr_t b = (uintptr_t)base;
    out.reserve(ptrs.size());
    for (uintptr_t p : ptrs) out.push_back((size_t)(p - b));
    return out;
  }

  // Byte extents of the six regions above, identical for every expert in this
  // partition. Needed to cudaHostRegister exactly the pages the gather reads.
  std::vector<size_t> expert_host_bytes() const {
    const int group_size = config_.quant_config.group_size;
    const size_t elems = (size_t)config_.intermediate_size * config_.hidden_size;
    const size_t w = elems / 2;
    const size_t s = (elems / group_size) * sizeof(float);
    return {w, s, w, s, w, s};
  }

  // Stream this CPU-TP partition's slice of one expert into the GPU cutlass W4A8
  // staging buffers for the kt full-GPU prefill path. The packed backend keeps
  // weights in the same [N, K/2] packed int4 layout as the on-disk W4AFP8 export
  // (BufferB::qweight_packed; low nibble = even k, high nibble = odd k,
  // two's-complement) and per-group fp32 scales (BufferB::scales) — byte-identical
  // to what cutlass_w4a8_moe consumes after the python-side interleave. So this is
  // a direct memcpy of the packed bytes + fp32->bf16 scale conversion, mirroring
  // the non-packed rawint4-moe.hpp implementation verbatim (only the BufferB field
  // names differ: ->qweight_packed vs ->b, ->scales vs ->d). Origin: kt-sglang 耦合
  // (W4AFP8 GLM-5.2 full-GPU prefill support for the packed AVX-512 backend).
  void write_weights_to_buffer(int gpu_tp_count, int cpu_tp_count, int expert_id, const GeneralMOEConfig& full_config,
                               const std::vector<uintptr_t>& w13_weight_ptrs,
                               const std::vector<uintptr_t>& w13_scale_ptrs,
                               const std::vector<uintptr_t>& w2_weight_ptrs,
                               const std::vector<uintptr_t>& w2_scale_ptrs) const {
    if (expert_id < 0 || expert_id >= config_.expert_num || gate_bb_[expert_id] == nullptr ||
        up_bb_[expert_id] == nullptr || down_bb_[expert_id] == nullptr) {
      throw std::runtime_error("PACKED RAWINT4 write_weights_to_buffer requested an expert without loaded weights");
    }
    const int group_size = config_.quant_config.group_size;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    size_t cpu_tp_weight_elem_count = (size_t)config_.intermediate_size * config_.hidden_size;
    size_t cpu_tp_weight_bytes = cpu_tp_weight_elem_count / 2;
    size_t cpu_tp_scale_elem_count = cpu_tp_weight_elem_count / group_size;
    size_t gpu_tp_weight_elem_count = (size_t)full_config.intermediate_size * full_config.hidden_size / gpu_tp_count;
    size_t gpu_tp_weight_bytes = gpu_tp_weight_elem_count / 2;
    size_t gpu_tp_scale_elem_count = gpu_tp_weight_elem_count / group_size;

    if (cpu_tp_count >= gpu_tp_count) {
      int target_gpu_tp = tp_part_idx / (cpu_tp_count / gpu_tp_count);
      int local_idx = tp_part_idx % (cpu_tp_count / gpu_tp_count);
      uint8_t* w13_weight_dst = (uint8_t*)w13_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w13_scale_dst = (ggml_bf16_t*)w13_scale_ptrs[target_gpu_tp];
      uint8_t* w2_weight_dst = (uint8_t*)w2_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w2_scale_dst = (ggml_bf16_t*)w2_scale_ptrs[target_gpu_tp];
      size_t offset_in_gpu_weight = local_idx * cpu_tp_weight_bytes;
      size_t offset_in_gpu_scale = local_idx * cpu_tp_scale_elem_count;

      constexpr int NUM_WEIGHT_TASKS = 8;
      constexpr int MIN_COLS_PER_TASK = 128;
      int num_down_tasks = std::min(std::max(1, config_.hidden_size / MIN_COLS_PER_TASK), 32);
      int total_tasks = NUM_WEIGHT_TASKS * 2 + num_down_tasks + 2;
      size_t weight_chunk_size = (cpu_tp_weight_bytes + NUM_WEIGHT_TASKS - 1) / NUM_WEIGHT_TASKS;
      weight_chunk_size = (weight_chunk_size + 63) & ~63ULL;

      pool->do_work_stealing_job(
          total_tasks, nullptr,
          [=, this](int task_id) {
            if (task_id < NUM_WEIGHT_TASKS) {
              size_t start = (size_t)task_id * weight_chunk_size;
              size_t end = std::min(start + weight_chunk_size, cpu_tp_weight_bytes);
              if (start < end)
                std::memcpy(w13_weight_dst + offset_in_gpu_weight + start,
                            gate_bb_[expert_id]->qweight_packed + start, end - start);
            } else if (task_id < NUM_WEIGHT_TASKS * 2) {
              int chunk_idx = task_id - NUM_WEIGHT_TASKS;
              size_t start = (size_t)chunk_idx * weight_chunk_size;
              size_t end = std::min(start + weight_chunk_size, cpu_tp_weight_bytes);
              if (start < end)
                std::memcpy(w13_weight_dst + offset_in_gpu_weight + gpu_tp_weight_bytes + start,
                            up_bb_[expert_id]->qweight_packed + start, end - start);
            } else if (task_id < NUM_WEIGHT_TASKS * 2 + num_down_tasks) {
              int chunk_idx = task_id - NUM_WEIGHT_TASKS * 2;
              size_t cols_per_chunk = (config_.hidden_size + num_down_tasks - 1) / num_down_tasks;
              size_t col_start = (size_t)chunk_idx * cols_per_chunk;
              size_t col_end = std::min(col_start + cols_per_chunk, (size_t)config_.hidden_size);
              size_t weight_per_col = config_.intermediate_size >> 1;
              size_t scale_per_col = config_.intermediate_size / group_size;
              size_t gpu_weight_stride = (full_config.intermediate_size / gpu_tp_count) >> 1;
              size_t gpu_scale_stride = (full_config.intermediate_size / gpu_tp_count) / group_size;
              size_t gpu_weight_slice_offset = local_idx * weight_per_col;
              size_t gpu_scale_slice_offset = local_idx * scale_per_col;
              for (size_t col = col_start; col < col_end; col++) {
                std::memcpy(w2_weight_dst + col * gpu_weight_stride + gpu_weight_slice_offset,
                            down_bb_[expert_id]->qweight_packed + col * weight_per_col, weight_per_col);
                fp32_to_bf16(w2_scale_dst + col * gpu_scale_stride + gpu_scale_slice_offset,
                             down_bb_[expert_id]->scales + col * scale_per_col, scale_per_col);
              }
            } else if (task_id == NUM_WEIGHT_TASKS * 2 + num_down_tasks) {
              fp32_to_bf16(w13_scale_dst + offset_in_gpu_scale, gate_bb_[expert_id]->scales, cpu_tp_scale_elem_count);
            } else {
              fp32_to_bf16(w13_scale_dst + offset_in_gpu_scale + gpu_tp_scale_elem_count, up_bb_[expert_id]->scales,
                           cpu_tp_scale_elem_count);
            }
          },
          nullptr);
    } else {
      int gpu_tps_per_cpu_tp = gpu_tp_count / cpu_tp_count;
      int start_gpu_tp = tp_part_idx * gpu_tps_per_cpu_tp;
      size_t data_per_gpu_tp_weight = cpu_tp_weight_bytes / gpu_tps_per_cpu_tp;
      size_t data_per_gpu_tp_scale = cpu_tp_scale_elem_count / gpu_tps_per_cpu_tp;
      constexpr int NUM_WEIGHT_TASKS = 8;
      constexpr int MIN_COLS_PER_TASK = 128;
      int num_down_tasks = std::min(std::max(1, config_.hidden_size / MIN_COLS_PER_TASK), 32);
      int tasks_per_gpu_tp = NUM_WEIGHT_TASKS * 2 + num_down_tasks + 2;
      int total_tasks = tasks_per_gpu_tp * gpu_tps_per_cpu_tp;
      size_t weight_chunk_size = (data_per_gpu_tp_weight + NUM_WEIGHT_TASKS - 1) / NUM_WEIGHT_TASKS;
      weight_chunk_size = (weight_chunk_size + 63) & ~63ULL;

      pool->do_work_stealing_job(
          total_tasks, nullptr,
          [=, this, &w13_weight_ptrs, &w13_scale_ptrs, &w2_weight_ptrs, &w2_scale_ptrs](int task_id) {
            int local_gpu_idx = task_id / tasks_per_gpu_tp;
            int task_type = task_id % tasks_per_gpu_tp;
            int gpu_tp_idx = start_gpu_tp + local_gpu_idx;
            uint8_t* w13_weight_dst = (uint8_t*)w13_weight_ptrs[gpu_tp_idx];
            ggml_bf16_t* w13_scale_dst = (ggml_bf16_t*)w13_scale_ptrs[gpu_tp_idx];
            uint8_t* w2_weight_dst = (uint8_t*)w2_weight_ptrs[gpu_tp_idx];
            ggml_bf16_t* w2_scale_dst = (ggml_bf16_t*)w2_scale_ptrs[gpu_tp_idx];
            size_t cpu_offset_weight = (size_t)local_gpu_idx * data_per_gpu_tp_weight;
            size_t cpu_offset_scale = (size_t)local_gpu_idx * data_per_gpu_tp_scale;
            if (task_type < NUM_WEIGHT_TASKS) {
              size_t start = (size_t)task_type * weight_chunk_size;
              size_t end = std::min(start + weight_chunk_size, data_per_gpu_tp_weight);
              if (start < end)
                std::memcpy(w13_weight_dst + start, gate_bb_[expert_id]->qweight_packed + cpu_offset_weight + start,
                            end - start);
            } else if (task_type < NUM_WEIGHT_TASKS * 2) {
              int chunk_idx = task_type - NUM_WEIGHT_TASKS;
              size_t start = (size_t)chunk_idx * weight_chunk_size;
              size_t end = std::min(start + weight_chunk_size, data_per_gpu_tp_weight);
              if (start < end)
                std::memcpy(w13_weight_dst + gpu_tp_weight_bytes + start,
                            up_bb_[expert_id]->qweight_packed + cpu_offset_weight + start, end - start);
            } else if (task_type < NUM_WEIGHT_TASKS * 2 + num_down_tasks) {
              int chunk_idx = task_type - NUM_WEIGHT_TASKS * 2;
              size_t cols_per_chunk = (config_.hidden_size + num_down_tasks - 1) / num_down_tasks;
              size_t col_start = (size_t)chunk_idx * cols_per_chunk;
              size_t col_end = std::min(col_start + cols_per_chunk, (size_t)config_.hidden_size);
              size_t weight_per_gpu_col = (config_.intermediate_size / gpu_tps_per_cpu_tp) >> 1;
              size_t scale_per_gpu_col = (config_.intermediate_size / gpu_tps_per_cpu_tp) / group_size;
              for (size_t col = col_start; col < col_end; col++) {
                size_t col_offset_weight = (col * config_.intermediate_size / 2) +
                                           (local_gpu_idx * data_per_gpu_tp_weight / config_.hidden_size);
                size_t col_offset_scale = (col * (config_.intermediate_size / group_size)) +
                                          (local_gpu_idx * data_per_gpu_tp_scale / config_.hidden_size);
                std::memcpy(w2_weight_dst + col * weight_per_gpu_col,
                            down_bb_[expert_id]->qweight_packed + col_offset_weight, weight_per_gpu_col);
                fp32_to_bf16(w2_scale_dst + col * scale_per_gpu_col, down_bb_[expert_id]->scales + col_offset_scale,
                             scale_per_gpu_col);
              }
            } else if (task_type == NUM_WEIGHT_TASKS * 2 + num_down_tasks) {
              fp32_to_bf16(w13_scale_dst, gate_bb_[expert_id]->scales + cpu_offset_scale, data_per_gpu_tp_scale);
            } else {
              fp32_to_bf16(w13_scale_dst + gpu_tp_scale_elem_count, up_bb_[expert_id]->scales + cpu_offset_scale,
                           data_per_gpu_tp_scale);
            }
          },
	          nullptr);
	    }
	  }

  void write_weights_to_buffer_single_thread(int gpu_tp_count, int cpu_tp_count, int expert_id,
                                             const GeneralMOEConfig& full_config,
                                             const std::vector<uintptr_t>& w13_weight_ptrs,
                                             const std::vector<uintptr_t>& w13_scale_ptrs,
                                             const std::vector<uintptr_t>& w2_weight_ptrs,
                                             const std::vector<uintptr_t>& w2_scale_ptrs) const {
    if (expert_id < 0 || expert_id >= config_.expert_num || gate_bb_[expert_id] == nullptr ||
        up_bb_[expert_id] == nullptr || down_bb_[expert_id] == nullptr) {
      throw std::runtime_error("PACKED RAWINT4 write_weights_to_buffer requested an expert without loaded weights");
    }
    const int group_size = config_.quant_config.group_size;
    const size_t cpu_tp_weight_elem_count = (size_t)config_.intermediate_size * config_.hidden_size;
    const size_t cpu_tp_weight_bytes = cpu_tp_weight_elem_count / 2;
    const size_t cpu_tp_scale_elem_count = cpu_tp_weight_elem_count / group_size;
    const size_t gpu_tp_weight_elem_count = (size_t)full_config.intermediate_size * full_config.hidden_size / gpu_tp_count;
    const size_t gpu_tp_weight_bytes = gpu_tp_weight_elem_count / 2;
    const size_t gpu_tp_scale_elem_count = gpu_tp_weight_elem_count / group_size;
    bool debug = std::getenv("KT_TOPK_DEBUG") != nullptr;

    if (cpu_tp_count >= gpu_tp_count) {
      int target_gpu_tp = tp_part_idx / (cpu_tp_count / gpu_tp_count);
      int local_idx = tp_part_idx % (cpu_tp_count / gpu_tp_count);
      uint8_t* w13_weight_dst = (uint8_t*)w13_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w13_scale_dst = (ggml_bf16_t*)w13_scale_ptrs[target_gpu_tp];
      uint8_t* w2_weight_dst = (uint8_t*)w2_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w2_scale_dst = (ggml_bf16_t*)w2_scale_ptrs[target_gpu_tp];
      size_t offset_in_gpu_weight = local_idx * cpu_tp_weight_bytes;
      size_t offset_in_gpu_scale = local_idx * cpu_tp_scale_elem_count;
      size_t weight_per_col = config_.intermediate_size >> 1;
      size_t scale_per_col = config_.intermediate_size / group_size;
      size_t gpu_weight_stride = (full_config.intermediate_size / gpu_tp_count) >> 1;
      size_t gpu_scale_stride = (full_config.intermediate_size / gpu_tp_count) / group_size;
      size_t gpu_weight_slice_offset = local_idx * weight_per_col;
      size_t gpu_scale_slice_offset = local_idx * scale_per_col;

      if (debug) {
        std::fprintf(stderr,
                     "[kt-topk] tp-copy tp=%d expert=%d target_gpu_tp=%d local_idx=%d w13=%p s13=%p w2=%p s2=%p\n",
                     tp_part_idx, expert_id, target_gpu_tp, local_idx, w13_weight_dst, w13_scale_dst, w2_weight_dst,
                     w2_scale_dst);
        std::fflush(stderr);
      }
      std::memcpy(w13_weight_dst + offset_in_gpu_weight, gate_bb_[expert_id]->qweight_packed, cpu_tp_weight_bytes);
      std::memcpy(w13_weight_dst + offset_in_gpu_weight + gpu_tp_weight_bytes, up_bb_[expert_id]->qweight_packed,
                  cpu_tp_weight_bytes);
      fp32_to_bf16(w13_scale_dst + offset_in_gpu_scale, gate_bb_[expert_id]->scales, cpu_tp_scale_elem_count);
      fp32_to_bf16(w13_scale_dst + offset_in_gpu_scale + gpu_tp_scale_elem_count, up_bb_[expert_id]->scales,
                   cpu_tp_scale_elem_count);
      for (size_t col = 0; col < (size_t)config_.hidden_size; col++) {
        std::memcpy(w2_weight_dst + col * gpu_weight_stride + gpu_weight_slice_offset,
                    down_bb_[expert_id]->qweight_packed + col * weight_per_col, weight_per_col);
        fp32_to_bf16(w2_scale_dst + col * gpu_scale_stride + gpu_scale_slice_offset,
                     down_bb_[expert_id]->scales + col * scale_per_col, scale_per_col);
      }
    } else {
      int gpu_tps_per_cpu_tp = gpu_tp_count / cpu_tp_count;
      int start_gpu_tp = tp_part_idx * gpu_tps_per_cpu_tp;
      size_t data_per_gpu_tp_weight = cpu_tp_weight_bytes / gpu_tps_per_cpu_tp;
      size_t data_per_gpu_tp_scale = cpu_tp_scale_elem_count / gpu_tps_per_cpu_tp;

      for (int local_gpu_idx = 0; local_gpu_idx < gpu_tps_per_cpu_tp; ++local_gpu_idx) {
        int gpu_tp_idx = start_gpu_tp + local_gpu_idx;
        uint8_t* w13_weight_dst = (uint8_t*)w13_weight_ptrs[gpu_tp_idx];
        ggml_bf16_t* w13_scale_dst = (ggml_bf16_t*)w13_scale_ptrs[gpu_tp_idx];
        uint8_t* w2_weight_dst = (uint8_t*)w2_weight_ptrs[gpu_tp_idx];
        ggml_bf16_t* w2_scale_dst = (ggml_bf16_t*)w2_scale_ptrs[gpu_tp_idx];
        size_t cpu_offset_weight = (size_t)local_gpu_idx * data_per_gpu_tp_weight;
        size_t cpu_offset_scale = (size_t)local_gpu_idx * data_per_gpu_tp_scale;
        size_t weight_per_gpu_col = (config_.intermediate_size / gpu_tps_per_cpu_tp) >> 1;
        size_t scale_per_gpu_col = (config_.intermediate_size / gpu_tps_per_cpu_tp) / group_size;

        if (debug) {
          std::fprintf(stderr, "[kt-topk] tp-copy tp=%d expert=%d gpu_tp=%d w13=%p s13=%p w2=%p s2=%p\n",
                       tp_part_idx, expert_id, gpu_tp_idx, w13_weight_dst, w13_scale_dst, w2_weight_dst, w2_scale_dst);
          std::fflush(stderr);
        }
        std::memcpy(w13_weight_dst, gate_bb_[expert_id]->qweight_packed + cpu_offset_weight, data_per_gpu_tp_weight);
        std::memcpy(w13_weight_dst + gpu_tp_weight_bytes, up_bb_[expert_id]->qweight_packed + cpu_offset_weight,
                    data_per_gpu_tp_weight);
        fp32_to_bf16(w13_scale_dst, gate_bb_[expert_id]->scales + cpu_offset_scale, data_per_gpu_tp_scale);
        fp32_to_bf16(w13_scale_dst + gpu_tp_scale_elem_count, up_bb_[expert_id]->scales + cpu_offset_scale,
                     data_per_gpu_tp_scale);
        for (size_t col = 0; col < (size_t)config_.hidden_size; col++) {
          size_t col_offset_weight =
              (col * config_.intermediate_size / 2) + (local_gpu_idx * data_per_gpu_tp_weight / config_.hidden_size);
          size_t col_offset_scale = (col * (config_.intermediate_size / group_size)) +
                                    (local_gpu_idx * data_per_gpu_tp_scale / config_.hidden_size);
          std::memcpy(w2_weight_dst + col * weight_per_gpu_col, down_bb_[expert_id]->qweight_packed + col_offset_weight,
                      weight_per_gpu_col);
          fp32_to_bf16(w2_scale_dst + col * scale_per_gpu_col, down_bb_[expert_id]->scales + col_offset_scale,
                       scale_per_gpu_col);
        }
      }
    }
  }
};

template <typename K>
class TP_MOE<AVX512_RAW_INT4_PACKED_MOE_TP<K>>
    : public TP_MOE<AVX2_MOE_BASE<K, AVX512_RAW_INT4_PACKED_MOE_TP<K>>> {
 public:
  using Base = TP_MOE<AVX2_MOE_BASE<K, AVX512_RAW_INT4_PACKED_MOE_TP<K>>>;
  using Base::Base;

  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;

    // Weights arrive either as flat concatenated buffers (config.gate_proj) or as per-expert
    // pointers (config.gate_projs, what the SGLang NativeMoEWrapper passes). Both are COPIED
    // into TP-sliced per-NUMA buffers here (with the down column-gather), mirroring the FP8
    // backend, so this path works at any kt_threadpool_count (incl. 2 + CUDA graph). The
    // packing win is on the inference weight stream, not the one-time load copy.
    const bool use_per_expert_ptrs = !config.gate_projs.empty();
    if (config.gate_projs.empty() && config.gate_proj == nullptr) {
      throw std::runtime_error("AVX-512 PACKED RAWINT4 MoE only supports flat packed INT4 with KGroup bf16 scales");
    }

    const int group_size = config.quant_config.group_size;
    if (group_size == 0) {
      throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size > 0");
    }

    // Build TP-sliced flat buffers per NUMA partition (source layout mirrors rawint4-moe.hpp).
    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      size_t weight_elem_count = (size_t)tpc.intermediate_size * tpc.hidden_size;
      size_t scales_elem_count = ((size_t)tpc.hidden_size / group_size) * tpc.intermediate_size;
      tpc.gate_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
      tpc.up_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
      tpc.down_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
      tpc.gate_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];
      tpc.up_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];
      tpc.down_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];

      pool->get_subpool(i)->do_work_stealing_job(
          tpc.expert_num, nullptr,
          [&, i](int expert_id_) {
            size_t expert_id = expert_map(physical_to_logical_map, expert_id_);
            if (config.should_skip_expert(expert_id)) return;  // GPU experts: not staged on CPU

            uint8_t* src_gate;
            uint8_t* src_up;
            uint8_t* src_down;
            ggml_bf16_t* src_gate_scale;
            ggml_bf16_t* src_up_scale;
            ggml_bf16_t* src_down_scale;
            if (use_per_expert_ptrs) {
              // Per-expert pointers already address one expert's full [N, K/2] / [N, K/gs] tensors.
              src_gate = (uint8_t*)config.gate_projs[0][expert_id];
              src_up = (uint8_t*)config.up_projs[0][expert_id];
              src_down = (uint8_t*)config.down_projs[0][expert_id];
              src_gate_scale = (ggml_bf16_t*)config.gate_scales[0][expert_id];
              src_up_scale = (ggml_bf16_t*)config.up_scales[0][expert_id];
              src_down_scale = (ggml_bf16_t*)config.down_scales[0][expert_id];
            } else {
              src_gate =
                  (uint8_t*)config.gate_proj + ((expert_id * (size_t)config.intermediate_size * config.hidden_size) >> 1);
              src_up =
                  (uint8_t*)config.up_proj + ((expert_id * (size_t)config.intermediate_size * config.hidden_size) >> 1);
              src_down =
                  (uint8_t*)config.down_proj + ((expert_id * (size_t)config.intermediate_size * config.hidden_size) >> 1);
              src_gate_scale = (ggml_bf16_t*)config.gate_scale +
                               expert_id * ((size_t)config.hidden_size / group_size) * config.intermediate_size;
              src_up_scale = (ggml_bf16_t*)config.up_scale +
                             expert_id * ((size_t)config.hidden_size / group_size) * config.intermediate_size;
              src_down_scale = (ggml_bf16_t*)config.down_scale +
                               expert_id * ((size_t)config.intermediate_size / group_size) * config.hidden_size;
            }

            // Gate/Up: contiguous slice along N (intermediate).
            std::memcpy((uint8_t*)tpc.gate_proj + ((expert_id * weight_elem_count) >> 1),
                        src_gate + ((i * weight_elem_count) >> 1), weight_elem_count >> 1);
            std::memcpy((uint8_t*)tpc.up_proj + ((expert_id * weight_elem_count) >> 1),
                        src_up + ((i * weight_elem_count) >> 1), weight_elem_count >> 1);
            std::memcpy((ggml_bf16_t*)tpc.gate_scale + expert_id * scales_elem_count,
                        src_gate_scale + i * scales_elem_count, sizeof(ggml_bf16_t) * scales_elem_count);
            std::memcpy((ggml_bf16_t*)tpc.up_scale + expert_id * scales_elem_count,
                        src_up_scale + i * scales_elem_count, sizeof(ggml_bf16_t) * scales_elem_count);

            // Down: column-gather across N (hidden) rows for the TP-sliced K (intermediate).
            for (size_t col = 0; col < (size_t)config.hidden_size; col++) {
              std::memcpy(
                  (uint8_t*)tpc.down_proj + ((expert_id * weight_elem_count + col * tpc.intermediate_size) >> 1),
                  src_down + ((col * config.intermediate_size + i * tpc.intermediate_size) >> 1),
                  tpc.intermediate_size >> 1);
              std::memcpy((ggml_bf16_t*)tpc.down_scale +
                              (expert_id * scales_elem_count + col * (tpc.intermediate_size / group_size)),
                          src_down_scale + (col * (config.intermediate_size / group_size) +
                                            i * (tpc.intermediate_size / group_size)),
                          sizeof(ggml_bf16_t) * (tpc.intermediate_size / group_size));
            }
          },
          nullptr);
      printf("AVX-512-VNNI PACKED RAWINT4 TP %d load weight done.\n", i);
    });

    DO_TPS_LOAD_WEIGHTS(pool);

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      delete[] (uint8_t*)tpc.gate_proj;
      delete[] (uint8_t*)tpc.up_proj;
      delete[] (uint8_t*)tpc.down_proj;
      delete[] (ggml_bf16_t*)tpc.gate_scale;
      delete[] (ggml_bf16_t*)tpc.up_scale;
      delete[] (ggml_bf16_t*)tpc.down_scale;
    });

    this->weights_loaded = true;
  }

  // --- three-tier expert store: promote ONE expert into the CPU store -------
  // Same gather as load_weights (gate/up are a contiguous N-slice, down needs a
  // column gather across the TP-sliced K) but for a single expert, reading
  // straight from the caller's mmap'd safetensors instead of a whole-layer temp
  // buffer. Runs on the CPU pool between decode steps; the expert must still be
  // masked out while it executes.
  //
  // Sources are the on-disk W4AFP8 layout for one expert:
  //   gate/up   [intermediate_size, hidden_size/2] packed int4
  //   down      [hidden_size, intermediate_size/2] packed int4
  //   *_scale   bf16 group scales matching each
  void load_expert(int expert_id, uintptr_t gate_ptr, uintptr_t up_ptr, uintptr_t down_ptr, uintptr_t gate_scale_ptr,
                   uintptr_t up_scale_ptr, uintptr_t down_scale_ptr) {
    auto& config = this->config;
    auto pool = config.pool;
    const int group_size = config.quant_config.group_size;
    if (group_size == 0) throw std::runtime_error("AVX-512 PACKED RAWINT4 requires group_size > 0");
    if (expert_id < 0 || expert_id >= config.expert_num)
      throw std::runtime_error("load_expert: expert_id out of range");

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = this->tps[i]->config_;
      const size_t weight_elem_count = (size_t)tpc.intermediate_size * tpc.hidden_size;
      const size_t scales_elem_count = ((size_t)tpc.hidden_size / group_size) * tpc.intermediate_size;

      // Gate/Up: this partition's contiguous slice along N (intermediate).
      const uint8_t* gate_src = (const uint8_t*)gate_ptr + ((i * weight_elem_count) >> 1);
      const uint8_t* up_src = (const uint8_t*)up_ptr + ((i * weight_elem_count) >> 1);
      const ggml_bf16_t* gate_sc_src = (const ggml_bf16_t*)gate_scale_ptr + i * scales_elem_count;
      const ggml_bf16_t* up_sc_src = (const ggml_bf16_t*)up_scale_ptr + i * scales_elem_count;

      // Down: gather this partition's K-slice out of every hidden row.
      std::vector<uint8_t> down_buf(weight_elem_count >> 1);
      std::vector<ggml_bf16_t> down_scale_buf(scales_elem_count);
      const uint8_t* down_full = (const uint8_t*)down_ptr;
      const ggml_bf16_t* down_scale_full = (const ggml_bf16_t*)down_scale_ptr;
      for (size_t col = 0; col < (size_t)config.hidden_size; col++) {
        std::memcpy(down_buf.data() + ((col * tpc.intermediate_size) >> 1),
                    down_full + ((col * config.intermediate_size + i * tpc.intermediate_size) >> 1),
                    tpc.intermediate_size >> 1);
        std::memcpy(down_scale_buf.data() + col * (tpc.intermediate_size / group_size),
                    down_scale_full + (col * (config.intermediate_size / group_size) +
                                       i * (tpc.intermediate_size / group_size)),
                    sizeof(ggml_bf16_t) * (tpc.intermediate_size / group_size));
      }

      const int nth = K::recommended_nth(tpc.intermediate_size);
      pool->get_subpool(i)->do_work_stealing_job(
          nth, nullptr,
          [&, i](int ith) {
            this->tps[i]->load_one_expert(expert_id, gate_src, gate_sc_src, up_src, up_sc_src, down_buf.data(),
                                          down_scale_buf.data(), ith, nth);
          },
          nullptr);
    });
  }

  // Three-tier expert store: drop one expert from host RAM across every NUMA
  // partition. Pairs with load_expert; see AVX2_MOE_BASE::release_expert for
  // why the virtual mapping survives and a stray read yields zeros.
  void release_expert(int expert_id) {
    this->config.pool->dispense_backend()->do_numa_job(
        [&, this](int i) { this->tps[i]->release_expert(expert_id); });
  }

  // Boot-time export of the whole CPU store's addressing, so the streaming path
  // can cudaHostRegister it once and then gather experts out of it in place at
  // decode time. Shape: ptrs[tp_partition][expert] = the six regions listed on
  // AVX512_RAW_INT4_PACKED_MOE_TP::expert_host_ptrs. A GPU-tier expert yields an
  // empty inner vector — it is resident already and is never streamed.
  // Origin: expert-streaming-hybrid (Stage C in-graph UVA gather).
  std::vector<std::vector<std::vector<uintptr_t>>> expert_store_ptrs() const {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    std::vector<std::vector<std::vector<uintptr_t>>> out(this->tp_count);
    for (int i = 0; i < this->tp_count; ++i) {
      out[i].resize(this->config.expert_num);
      for (int e = 0; e < this->config.expert_num; ++e) {
        out[i][e] = this->tps[i]->expert_host_ptrs(e);
      }
    }
    return out;
  }

  std::vector<size_t> expert_store_bytes() const {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    return this->tps[0]->expert_host_bytes();
  }

  // Everything another process needs to map this layer's store and address every
  // expert in it: one (name, size, offsets[expert][6]) triple per TP partition.
  // An empty name means KT_STORE_SHM was off for this run.
  std::vector<std::string> expert_store_shm_names() const {
    std::vector<std::string> out;
    for (int i = 0; i < this->tp_count; ++i) out.push_back(this->tps[i]->store_shm_name());
    return out;
  }

  std::vector<size_t> expert_store_shm_sizes() const {
    std::vector<size_t> out;
    for (int i = 0; i < this->tp_count; ++i) out.push_back(this->tps[i]->store_shm_size());
    return out;
  }

  std::vector<std::vector<std::vector<size_t>>> expert_store_offsets() const {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    std::vector<std::vector<std::vector<size_t>>> out(this->tp_count);
    for (int i = 0; i < this->tp_count; ++i) {
      out[i].resize(this->config.expert_num);
      for (int e = 0; e < this->config.expert_num; ++e) {
        out[i][e] = this->tps[i]->expert_host_offsets(e);
      }
    }
    return out;
  }

  void write_weight_scale_to_buffer(int gpu_tp_count, int expert_id, const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    if ((int)w13_weight_ptrs.size() != gpu_tp_count || (int)w13_scale_ptrs.size() != gpu_tp_count ||
        (int)w2_weight_ptrs.size() != gpu_tp_count || (int)w2_scale_ptrs.size() != gpu_tp_count) {
      throw std::runtime_error("Pointer arrays size must match gpu_tp_count");
    }
    this->config.pool->dispense_backend()->do_numa_job([&, this](int i) {
      this->tps[i]->write_weights_to_buffer(gpu_tp_count, this->tp_count, expert_id, this->config, w13_weight_ptrs,
                                            w13_scale_ptrs, w2_weight_ptrs, w2_scale_ptrs);
    });
  }

  void write_weight_scale_to_buffer_serial(int gpu_tp_count, int expert_id,
                                           const std::vector<uintptr_t>& w13_weight_ptrs,
                                           const std::vector<uintptr_t>& w13_scale_ptrs,
                                           const std::vector<uintptr_t>& w2_weight_ptrs,
                                           const std::vector<uintptr_t>& w2_scale_ptrs) {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    if ((int)w13_weight_ptrs.size() != gpu_tp_count || (int)w13_scale_ptrs.size() != gpu_tp_count ||
        (int)w2_weight_ptrs.size() != gpu_tp_count || (int)w2_scale_ptrs.size() != gpu_tp_count) {
      throw std::runtime_error("Pointer arrays size must match gpu_tp_count");
    }
    bool debug = std::getenv("KT_TOPK_DEBUG") != nullptr;
    for (int i = 0; i < this->tp_count; ++i) {
      if (debug) {
        std::fprintf(stderr, "[kt-topk] serial tp=%d expert=%d\n", i, expert_id);
        std::fflush(stderr);
      }
      this->tps[i]->write_weights_to_buffer_single_thread(gpu_tp_count, this->tp_count, expert_id, this->config,
                                                          w13_weight_ptrs, w13_scale_ptrs, w2_weight_ptrs,
                                                          w2_scale_ptrs);
    }
  }

  void write_weight_scale_to_buffer_local(int gpu_tp_count, int local_gpu_tp, int expert_id,
                                          const std::vector<uintptr_t>& w13_weight_ptrs,
                                          const std::vector<uintptr_t>& w13_scale_ptrs,
                                          const std::vector<uintptr_t>& w2_weight_ptrs,
                                          const std::vector<uintptr_t>& w2_scale_ptrs) {
    if (this->weights_loaded == false) throw std::runtime_error("Not Loaded");
    if ((int)w13_weight_ptrs.size() != gpu_tp_count || (int)w13_scale_ptrs.size() != gpu_tp_count ||
        (int)w2_weight_ptrs.size() != gpu_tp_count || (int)w2_scale_ptrs.size() != gpu_tp_count) {
      throw std::runtime_error("Pointer arrays size must match gpu_tp_count");
    }
    if (this->tp_count < gpu_tp_count) {
      throw std::runtime_error("Local top-k streaming currently requires cpu_tp_count >= gpu_tp_count");
    }
    bool debug = std::getenv("KT_TOPK_DEBUG") != nullptr;
    int cpu_per_gpu_tp = this->tp_count / gpu_tp_count;
    for (int i = 0; i < this->tp_count; ++i) {
      int target_gpu_tp = i / cpu_per_gpu_tp;
      if (target_gpu_tp != local_gpu_tp) continue;
      if (debug) {
        std::fprintf(stderr, "[kt-topk] local tp=%d gpu_tp=%d expert=%d\n", i, local_gpu_tp, expert_id);
        std::fflush(stderr);
      }
      this->tps[i]->write_weights_to_buffer_single_thread(gpu_tp_count, this->tp_count, expert_id, this->config,
                                                          w13_weight_ptrs, w13_scale_ptrs, w2_weight_ptrs,
                                                          w2_scale_ptrs);
    }
  }
};

#undef KT_AVX512_RAWINT4_PACKED_TARGET

#endif  // CPUINFER_OPERATOR_AVX2_RAW_INT4_PACKED_AVX512_MOE_H
