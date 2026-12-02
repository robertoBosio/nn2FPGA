#pragma once

#include <ac_channel.h>
#include <cstddef>

template <typename TWord, size_t IN_HEIGHT, size_t IN_WIDTH, size_t IN_CH,
          size_t FH, size_t FW, size_t STRIDE_H, size_t STRIDE_W,
          size_t DILATION_H, size_t DILATION_W, size_t PAD_T, size_t PAD_L,
          size_t PAD_B, size_t PAD_R, size_t POS_H, size_t POS_W, size_t W_PAR,
          size_t CH_PAR>
class StreamingWindowSelector {
  static constexpr size_t FW_EXPAND = FW + (W_PAR - 1) * STRIDE_W;
  static constexpr size_t TOP_BORDER = (PAD_T > POS_H) ? 0 : POS_H - PAD_T;
  static constexpr size_t LEFT_BORDER = (PAD_L > POS_W) ? 0 : POS_W - PAD_L;
  static constexpr size_t BOTTOM_BORDER =
      IN_HEIGHT - ((FH - 1 - POS_H) - PAD_B);
  static constexpr size_t RIGHT_BORDER =
      IN_WIDTH - ((FW_EXPAND - 1 - POS_W) - PAD_R);
  static constexpr size_t W_STREAM = (POS_W + PAD_L * (W_PAR - 1)) % W_PAR;
  static constexpr size_t H_ROW_MOD =
      (POS_H + PAD_T * (STRIDE_H - 1)) % STRIDE_H;
  static constexpr size_t W_COL_MOD =
      ((POS_W - PAD_L + (W_PAR * STRIDE_W)) / W_PAR) % STRIDE_W;
  static constexpr size_t WORDS_THIS_STREAM =
      (IN_WIDTH <= W_STREAM) ? 0 : ((IN_WIDTH - 1 - W_STREAM) / W_PAR + 1);

  static_assert(IN_CH % CH_PAR == 0, "IN_CH must be a multiple of CH_PAR");
  static_assert(FH > 0 && FW > 0, "FH and FW must be greater than 0");
  static_assert(STRIDE_H > 0 && STRIDE_W > 0,
                "STRIDE_H and STRIDE_W must be greater than 0");
  static_assert(DILATION_H == 1 && DILATION_W == 1,
                "DILATION_H and DILATION_W must be 1");

  static bool match(size_t i_h, size_t i_w_word) {
    const size_t col = W_STREAM + i_w_word * W_PAR;
    return i_h >= TOP_BORDER && i_h < BOTTOM_BORDER && col >= LEFT_BORDER &&
           col < RIGHT_BORDER && (i_h % STRIDE_H) == H_ROW_MOD &&
           (i_w_word % STRIDE_W) == W_COL_MOD;
  }

 public:
  #pragma hls_design block
  template <size_t HLS_TAG>
  void run(ac_channel<TWord> &i_data, ac_channel<TWord> &o_data,
           ac_channel<TWord> &o_shift_data) {
    for (size_t i_h = 0; i_h < IN_HEIGHT; i_h++) {
      for (size_t i_w_word = 0; i_w_word < WORDS_THIS_STREAM; i_w_word++) {
        for (size_t i_ch = 0; i_ch < IN_CH / CH_PAR; i_ch++) {
#pragma hls_pipeline_init_interval 1
          TWord in_word = i_data.read();
          if (match(i_h, i_w_word))
            o_data.write(in_word);
          o_shift_data.write(in_word);
        }
      }
    }
  }

  #pragma hls_design block
  template <size_t HLS_TAG>
  void run(ac_channel<TWord> &i_data, ac_channel<TWord> &o_data) {
    for (size_t i_h = 0; i_h < IN_HEIGHT; i_h++) {
      for (size_t i_w_word = 0; i_w_word < WORDS_THIS_STREAM; i_w_word++) {
        for (size_t i_ch = 0; i_ch < IN_CH / CH_PAR; i_ch++) {
#pragma hls_pipeline_init_interval 1
          TWord in_word = i_data.read();
          if (match(i_h, i_w_word))
            o_data.write(in_word);
        }
      }
    }
  }
};
