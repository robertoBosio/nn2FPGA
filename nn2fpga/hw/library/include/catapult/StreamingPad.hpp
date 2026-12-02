#pragma once

#include <ac_channel.h>
#include <cstddef>

template <typename TWord, typename TData, size_t IN_HEIGHT, size_t IN_WIDTH,
          size_t IN_CH, size_t FH, size_t FW, size_t STRIDE_H, size_t STRIDE_W,
          size_t DILATION_H, size_t DILATION_W, size_t PAD_T, size_t PAD_L,
          size_t PAD_B, size_t PAD_R, size_t W_PAR, size_t CH_PAR,
          int PAD_VALUE = 0>
class StreamingPad {
  static constexpr size_t FW_EXPAND = FW + (W_PAR - 1) * STRIDE_W;
  static constexpr size_t OUT_HEIGHT =
      (IN_HEIGHT + PAD_T + PAD_B - DILATION_H * (FH - 1) - 1) / STRIDE_H + 1;
  static constexpr size_t OUT_WIDTH =
      (IN_WIDTH + PAD_L + PAD_R - DILATION_W * (FW - 1) - 1) / STRIDE_W + 1;

  static_assert(IN_WIDTH % W_PAR == 0, "IN_WIDTH must be divisible by W_PAR");
  static_assert(OUT_WIDTH % W_PAR == 0,
                "OUT_WIDTH must be divisible by W_PAR");
  static_assert(IN_CH % CH_PAR == 0, "IN_CH must be divisible by CH_PAR");

 public:
  #pragma hls_design block
  template <size_t POS_H, size_t POS_W, size_t HLS_TAG>
  void run(ac_channel<TWord> &i_data, ac_channel<TWord> &o_data) {
    static_assert(POS_H < FH && POS_W < FW_EXPAND,
                  "padding position must be within the expanded window");
    for (size_t i_h = 0; i_h < OUT_HEIGHT; i_h++) {
      for (size_t i_w_word = 0; i_w_word < OUT_WIDTH / W_PAR; i_w_word++) {
        for (size_t i_ch = 0; i_ch < IN_CH; i_ch += CH_PAR) {
#pragma hls_pipeline_init_interval 1
          const size_t i_w = i_w_word * W_PAR;
          const int in_h = static_cast<int>(i_h * STRIDE_H + POS_H) - PAD_T;
          const int in_w = static_cast<int>(i_w * STRIDE_W + POS_W) - PAD_L;
          TWord in_word;
          if (in_h >= 0 && in_h < static_cast<int>(IN_HEIGHT) && in_w >= 0 &&
              in_w < static_cast<int>(IN_WIDTH)) {
            in_word = i_data.read();
          } else {
            for (size_t i_ch_par = 0; i_ch_par < CH_PAR; i_ch_par++)
              in_word[i_ch_par] = TData(PAD_VALUE);
          }
          o_data.write(in_word);
        }
      }
    }
  }

};
