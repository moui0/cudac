#ifndef __MMA_UTILS__
#define __MMA_UTILS__

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cute/arch/mma_sm90.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/layout.hpp>
#include <cute/numeric/complex.hpp>
#include <cute/numeric/numeric_types.hpp>

template <typename Config>
__device__ __forceinline__ void wgmma(uint64_t const& desc_a,
                                      uint64_t const& desc_b, float* d,
                                      uint32_t sp_meta) {
  using MNK = cute::Shape<typename cute::C<Config::MMA_M>::type,
                          typename cute::C<Config::MMA_N>::type,
                          typename cute::C<Config::MMA_K>::type>;
  using WGMMA =
      decltype(cute::SM90::GMMA::ss_op_selector_sparse<
               cute::half_t, cute::half_t, float, MNK,
               cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::MN>());
  if constexpr (Config::MMA_N == 8) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], sp_meta);
  } else if constexpr (Config::MMA_N == 16) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               sp_meta);
  } else if constexpr (Config::MMA_N == 24) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], sp_meta);
  } else if constexpr (Config::MMA_N == 32) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], sp_meta);
  } else if constexpr (Config::MMA_N == 40) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], sp_meta);
  } else if constexpr (Config::MMA_N == 48) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], sp_meta);
  } else if constexpr (Config::MMA_N == 56) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], sp_meta);
  } else if constexpr (Config::MMA_N == 64) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], sp_meta);
  } else if constexpr (Config::MMA_N == 72) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], sp_meta);
  } else if constexpr (Config::MMA_N == 80) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], sp_meta);
  } else if constexpr (Config::MMA_N == 88) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               sp_meta);
  } else if constexpr (Config::MMA_N == 96) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], sp_meta);
  } else if constexpr (Config::MMA_N == 104) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], sp_meta);
  } else if constexpr (Config::MMA_N == 112) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], sp_meta);
  } else if constexpr (Config::MMA_N == 120) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], sp_meta);
  } else if constexpr (Config::MMA_N == 128) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], sp_meta);
  } else if constexpr (Config::MMA_N == 136) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], sp_meta);
  } else if constexpr (Config::MMA_N == 144) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], sp_meta);
  } else if constexpr (Config::MMA_N == 152) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], sp_meta);
  } else if constexpr (Config::MMA_N == 160) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               sp_meta);
  } else if constexpr (Config::MMA_N == 168) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], sp_meta);
  } else if constexpr (Config::MMA_N == 176) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], sp_meta);
  } else if constexpr (Config::MMA_N == 184) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], sp_meta);
  } else if constexpr (Config::MMA_N == 192) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], sp_meta);
  } else if constexpr (Config::MMA_N == 200) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], sp_meta);
  } else if constexpr (Config::MMA_N == 208) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], sp_meta);
  } else if constexpr (Config::MMA_N == 216) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], d[104], d[105],
               d[106], d[107], sp_meta);
  } else if constexpr (Config::MMA_N == 224) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], d[104], d[105],
               d[106], d[107], d[108], d[109], d[110], d[111], sp_meta);
  } else if constexpr (Config::MMA_N == 232) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], d[104], d[105],
               d[106], d[107], d[108], d[109], d[110], d[111], d[112], d[113],
               d[114], d[115], sp_meta);
  } else if constexpr (Config::MMA_N == 240) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], d[104], d[105],
               d[106], d[107], d[108], d[109], d[110], d[111], d[112], d[113],
               d[114], d[115], d[116], d[117], d[118], d[119], sp_meta);
  } else if constexpr (Config::MMA_N == 248) {
    WGMMA::fma(
        desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8],
        d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16], d[17], d[18],
        d[19], d[20], d[21], d[22], d[23], d[24], d[25], d[26], d[27], d[28],
        d[29], d[30], d[31], d[32], d[33], d[34], d[35], d[36], d[37], d[38],
        d[39], d[40], d[41], d[42], d[43], d[44], d[45], d[46], d[47], d[48],
        d[49], d[50], d[51], d[52], d[53], d[54], d[55], d[56], d[57], d[58],
        d[59], d[60], d[61], d[62], d[63], d[64], d[65], d[66], d[67], d[68],
        d[69], d[70], d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78],
        d[79], d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
        d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97], d[98],
        d[99], d[100], d[101], d[102], d[103], d[104], d[105], d[106], d[107],
        d[108], d[109], d[110], d[111], d[112], d[113], d[114], d[115], d[116],
        d[117], d[118], d[119], d[120], d[121], d[122], d[123], sp_meta);
  } else if constexpr (Config::MMA_N == 256) {
    WGMMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
               d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16],
               d[17], d[18], d[19], d[20], d[21], d[22], d[23], d[24], d[25],
               d[26], d[27], d[28], d[29], d[30], d[31], d[32], d[33], d[34],
               d[35], d[36], d[37], d[38], d[39], d[40], d[41], d[42], d[43],
               d[44], d[45], d[46], d[47], d[48], d[49], d[50], d[51], d[52],
               d[53], d[54], d[55], d[56], d[57], d[58], d[59], d[60], d[61],
               d[62], d[63], d[64], d[65], d[66], d[67], d[68], d[69], d[70],
               d[71], d[72], d[73], d[74], d[75], d[76], d[77], d[78], d[79],
               d[80], d[81], d[82], d[83], d[84], d[85], d[86], d[87], d[88],
               d[89], d[90], d[91], d[92], d[93], d[94], d[95], d[96], d[97],
               d[98], d[99], d[100], d[101], d[102], d[103], d[104], d[105],
               d[106], d[107], d[108], d[109], d[110], d[111], d[112], d[113],
               d[114], d[115], d[116], d[117], d[118], d[119], d[120], d[121],
               d[122], d[123], d[124], d[125], d[126], d[127], sp_meta);
  } else {
    static_assert(Config::MMA_N == -1, "Unsupported mma shape N");
  }
}

template <typename dtype_t>
struct SM90_U32x2_STSM_N {
  __device__ __forceinline__ static void copy(dtype_t src_0, dtype_t src_1,
                                              void* smem_dst) {
    const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0),
                             *reinterpret_cast<uint32_t*>(&src_1)};
    asm volatile(
        "stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" ::"l"(
            smem_dst),
        "r"(src[0]), "r"(src[1]));
  }
};

template <typename dtype_t>
struct SM90_U32x4_STSM_N {
  __device__ __forceinline__ static void copy(dtype_t src_0, dtype_t src_1,
                                              dtype_t src_2, dtype_t src_3,
                                              void* smem_dst) {
    const uint32_t src[4] = {*reinterpret_cast<uint32_t*>(&src_0),
                             *reinterpret_cast<uint32_t*>(&src_1),
                             *reinterpret_cast<uint32_t*>(&src_2),
                             *reinterpret_cast<uint32_t*>(&src_3)};
    asm volatile(
        "stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" ::
            "l"(smem_dst),
        "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]));
  }
};

__forceinline__ __device__ void warpgroup_arrive() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__forceinline__ __device__ void warpgroup_commit_batch() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

__forceinline__ __device__ void warpgroup_fence_operand(float& reg) {
  asm volatile("" : "+f"(reg)::"memory");
}

template <int N>
__forceinline__ __device__ void warpgroup_wait() {
  static_assert(N >= 0 and N <= 7, "WGMMA wait: N must be in range [0, 7]");
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

__forceinline__ __device__ uint32_t get_lane_id() {
  uint32_t lane_id;
  asm("mov.u32 %0, %laneid;" : "=r"(lane_id));
  return lane_id;
}

union GmmaDescriptor {
  __host__ __device__ constexpr GmmaDescriptor() noexcept : desc_(0) {}

  __host__ __device__ constexpr GmmaDescriptor(uint64_t desc) noexcept
      : desc_(desc) {}

  __host__ __device__ constexpr GmmaDescriptor(GmmaDescriptor const& t) noexcept
      : desc_(t.desc_) {}

  __host__ __device__ constexpr GmmaDescriptor(GmmaDescriptor&& t) noexcept
      : desc_(t.desc_) {}

  __host__ __device__ constexpr GmmaDescriptor& operator=(
      GmmaDescriptor const& t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  __host__ __device__ constexpr GmmaDescriptor& operator=(
      GmmaDescriptor&& t) noexcept {
    desc_ = t.desc_;
    return *this;
  }

  uint64_t desc_;
  uint32_t reg32_[2];
  uint16_t reg16_[4];

  struct {
    uint16_t start_address_ : 14, : 2;
    uint16_t leading_byte_offset_ : 14, : 2;
    uint16_t stride_byte_offset_ : 14, : 2;
    uint8_t : 1, base_offset_ : 3, : 4;
    uint8_t : 6, layout_type_ : 2;
  } bitfield;

  // Decay to an `uint64_t`
  __host__ __device__ constexpr operator uint64_t() const noexcept {
    return desc_;
  }
};

template <class PointerType>
__device__ GmmaDescriptor make_smem_desc(PointerType smem_ptr, int layout_type,
                                         int leading_byte_offset = 0,
                                         int stride_byte_offset = 1024) {
  GmmaDescriptor desc;
  auto uint_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  desc.bitfield.start_address_ = uint_ptr >> 4;
  desc.bitfield.layout_type_ = layout_type;
  desc.bitfield.leading_byte_offset_ = leading_byte_offset >> 4;
  desc.bitfield.stride_byte_offset_ = stride_byte_offset >> 4;
  desc.bitfield.base_offset_ = 0;
  return desc;
}

#endif  // __MMA_UTILS__