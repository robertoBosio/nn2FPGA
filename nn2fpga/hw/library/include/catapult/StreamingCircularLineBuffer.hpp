#pragma once

#include <ac_channel.h>
#include <cstddef>

template <typename TWord, typename TData, size_t IN_HEIGHT, size_t IN_WIDTH,
          size_t IN_CH, size_t FH, size_t FW, size_t STRIDE_H,
          size_t STRIDE_W, size_t DILATION_H, size_t DILATION_W, size_t PAD_T,
          size_t PAD_L, size_t PAD_B, size_t PAD_R, size_t W_PAR,
          size_t CH_PAR, int PAD_VALUE = 0>
class StreamingCircularLineBuffer {
  static constexpr size_t FW_EXPAND = FW + (W_PAR - 1) * STRIDE_W;
  static constexpr size_t EMIT_LANE = (FW_EXPAND - 1) % W_PAR;
  static constexpr size_t PADDED_HEIGHT = IN_HEIGHT + PAD_T + PAD_B;
  static constexpr size_t PADDED_WIDTH = IN_WIDTH + PAD_L + PAD_R;
  static constexpr size_t OUT_HEIGHT =
      (IN_HEIGHT + PAD_T + PAD_B - DILATION_H * (FH - 1) - 1) / STRIDE_H + 1;
  static constexpr size_t OUT_WIDTH =
      (IN_WIDTH + PAD_L + PAD_R - DILATION_W * (FW - 1) - 1) / STRIDE_W + 1;
  static constexpr size_t PADDED_WORDS_PER_ROW = PADDED_WIDTH / W_PAR;
  static constexpr size_t CH_GROUPS = IN_CH / CH_PAR;
  static constexpr size_t ROW_DELAY_DEPTH = PADDED_WORDS_PER_ROW * CH_GROUPS;
  static constexpr size_t ROWBUF_ROWS = (FH > 1) ? (FH - 1) : 1;
  static constexpr bool IS_POINTWISE = (FH == 1) && (FW == 1);

  static bool should_load_input(size_t i_h, size_t i_w_word) {
    const size_t virt_col_start = i_w_word * W_PAR;
    const size_t input_load_lane = PAD_L % W_PAR;
    const size_t input_load_col = virt_col_start + input_load_lane;
    const bool real_row = (i_h >= PAD_T) && (i_h < PAD_T + IN_HEIGHT);
    return real_row && (input_load_col >= PAD_L) &&
           ((input_load_col - PAD_L) < IN_WIDTH);
  }

  static bool output_group_valid(size_t i_h, size_t i_w_word) {
    const size_t current_col = i_w_word * W_PAR + EMIT_LANE;
    const bool window_filled =
        (i_h >= FH - 1) && (current_col >= FW_EXPAND - 1);
    const size_t base_h = window_filled ? i_h - (FH - 1) : 0;
    const size_t base_w = window_filled ? current_col - (FW_EXPAND - 1) : 0;
    const bool stride_match = window_filled && ((base_h % STRIDE_H) == 0) &&
                              ((base_w % (STRIDE_W * W_PAR)) == 0);
    const size_t out_h = base_h / STRIDE_H;
    const size_t out_w = base_w / STRIDE_W;
    return stride_match && (out_h < OUT_HEIGHT) && (out_w + W_PAR <= OUT_WIDTH);
  }

  static TWord pad_word() {
    TWord word;
    for (size_t ch = 0; ch < CH_PAR; ch++)
      word[ch] = TData(PAD_VALUE);
    return word;
  }

  static void pipeline_body(ac_channel<TWord> i_data[W_PAR],
                            ac_channel<TWord> o_data[FH * FW_EXPAND],
                            TWord rowbuf[ROWBUF_ROWS][W_PAR][ROW_DELAY_DEPTH],
                            TWord window[CH_GROUPS][FH][FW_EXPAND],
                            TWord loaded_input[CH_GROUPS][W_PAR], size_t i_h,
                            size_t i_w_word, size_t i_ch) {
    const size_t rowbuf_index = i_w_word * CH_GROUPS + i_ch;
    const size_t virt_col_start = i_w_word * W_PAR;
    const size_t input_load_lane = PAD_L % W_PAR;
    const bool real_row = (i_h >= PAD_T) && (i_h < PAD_T + IN_HEIGHT);
    const bool load_input = should_load_input(i_h, i_w_word);

    TWord next_input[W_PAR];
    if (load_input)
#pragma hls_unroll yes
      for (size_t i_w_par = 0; i_w_par < W_PAR; i_w_par++)
        next_input[i_w_par] = i_data[i_w_par].read();

    TWord new_cols[FH][W_PAR];
    for (size_t i_w_par = 0; i_w_par < W_PAR; i_w_par++) {
      const size_t virt_col = virt_col_start + i_w_par;
      const bool real_col =
          (virt_col >= PAD_L) && (virt_col < PAD_L + IN_WIDTH);
      const bool real_pixel = real_row && real_col;
      const size_t real_lane = real_pixel ? (virt_col - PAD_L) % W_PAR : 0;
      const bool use_next_input = load_input && (i_w_par >= input_load_lane);
      TWord row_word = real_pixel
                           ? (use_next_input ? next_input[real_lane]
                                             : loaded_input[i_ch][real_lane])
                           : pad_word();
      new_cols[FH - 1][i_w_par] = row_word;

#pragma hls_unroll yes
      for (size_t i_fh = 0; i_fh < FH - 1; i_fh++) {
        TWord delayed_word = rowbuf[i_fh][i_w_par][rowbuf_index];
        rowbuf[i_fh][i_w_par][rowbuf_index] = row_word;
        new_cols[FH - 2 - i_fh][i_w_par] = delayed_word;
        row_word = delayed_word;
      }
    }

    if (load_input)
#pragma hls_unroll yes
      for (size_t i_w_par = 0; i_w_par < W_PAR; i_w_par++)
        loaded_input[i_ch][i_w_par] = next_input[i_w_par];

    bool output_valid_group = false;
    TWord output_window[FH][FW_EXPAND];
#pragma hls_unroll yes
    for (size_t i_w_par = 0; i_w_par < W_PAR; i_w_par++) {
#pragma hls_unroll yes
      for (size_t i_fh = 0; i_fh < FH; i_fh++) {
#pragma hls_unroll yes
        for (size_t i_fw = 0; i_fw < FW_EXPAND - 1; i_fw++)
          window[i_ch][i_fh][i_fw] = window[i_ch][i_fh][i_fw + 1];
        window[i_ch][i_fh][FW_EXPAND - 1] = new_cols[i_fh][i_w_par];
      }

      if (i_w_par == EMIT_LANE) {
        output_valid_group = output_group_valid(i_h, i_w_word);
#pragma hls_unroll yes
        for (size_t i_fh = 0; i_fh < FH; i_fh++)
#pragma hls_unroll yes
          for (size_t i_fw = 0; i_fw < FW_EXPAND; i_fw++)
            output_window[i_fh][i_fw] = window[i_ch][i_fh][i_fw];
      }
    }

    if (output_valid_group)
#pragma hls_unroll yes
      for (size_t i_fh = 0; i_fh < FH; i_fh++)
#pragma hls_unroll yes
        for (size_t i_fw = 0; i_fw < FW_EXPAND; i_fw++)
          o_data[i_fh * FW_EXPAND + i_fw].write(output_window[i_fh][i_fw]);
  }

  static void pointwise_body(ac_channel<TWord> i_data[W_PAR],
                             ac_channel<TWord> o_data[FH * FW_EXPAND],
                             size_t i_h, size_t i_w_word) {
    TWord input_word = i_data[0].read();
    if ((i_h % STRIDE_H) == 0 && (i_w_word % STRIDE_W) == 0)
      o_data[0].write(input_word);
  }

 public:
  static_assert(FH > 0 && FW > 0, "FH and FW must be greater than 0");
  static_assert(STRIDE_H > 0 && STRIDE_W > 0,
                "STRIDE_H and STRIDE_W must be greater than 0");
  static_assert(DILATION_H == 1 && DILATION_W == 1,
                "StreamingCircularLineBuffer currently supports dilation 1");
  static_assert(W_PAR > 0 && CH_PAR > 0,
                "parallelism factors must be greater than 0");
  static_assert(IN_CH % CH_PAR == 0, "IN_CH must be a multiple of CH_PAR");
  static_assert(IN_WIDTH % W_PAR == 0,
                "IN_WIDTH must be a multiple of W_PAR");
  static_assert(PADDED_WIDTH % W_PAR == 0,
                "PADDED_WIDTH must be a multiple of W_PAR");
  static_assert(OUT_WIDTH % W_PAR == 0,
                "OUT_WIDTH must be a multiple of W_PAR");
  static_assert(!IS_POINTWISE ||
                    (PAD_T == 0 && PAD_L == 0 && PAD_B == 0 && PAD_R == 0),
                "1x1 pointwise path does not support padding");
  static_assert(!IS_POINTWISE || W_PAR == 1,
                "1x1 pointwise path currently supports W_PAR=1");

  #pragma hls_design block
  template <size_t HLS_TAG>
  void run(ac_channel<TWord> i_data[W_PAR],
           ac_channel<TWord> o_data[FH * FW_EXPAND]) {
    TWord rowbuf[ROWBUF_ROWS][W_PAR][ROW_DELAY_DEPTH];
    TWord window[CH_GROUPS][FH][FW_EXPAND];
    TWord loaded_input[CH_GROUPS][W_PAR];

    for (size_t i_h = 0; i_h < PADDED_HEIGHT; i_h++) {
      for (size_t i_w_word = 0; i_w_word < PADDED_WORDS_PER_ROW; i_w_word++) {
#pragma hls_pipeline_init_interval 1
        for (size_t i_ch = 0; i_ch < CH_GROUPS; i_ch++) {
          if (IS_POINTWISE)
            pointwise_body(i_data, o_data, i_h, i_w_word);
          else
            pipeline_body(i_data, o_data, rowbuf, window, loaded_input, i_h,
                          i_w_word, i_ch);
        }
      }
    }
  }
};
