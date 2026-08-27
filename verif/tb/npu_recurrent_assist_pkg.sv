package npu_recurrent_assist_pkg;
  import "DPI-C" function int npu_dpi_gru_update_lane(
    input int z_q,
    input int r_q,
    input int candidate_x_q,
    input int candidate_h_q,
    input int h_previous_q,
    output int h_current_q
  );

  import "DPI-C" function int npu_dpi_lstm_update_lane(
    input int input_gate_q,
    input int forget_gate_q,
    input int candidate_q,
    input int output_gate_q,
    input int cell_previous_q,
    output int cell_current_q,
    output int hidden_current_q
  );
endpackage
