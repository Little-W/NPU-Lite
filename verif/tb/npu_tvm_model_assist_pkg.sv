package npu_tvm_model_assist_pkg;
  import "DPI-C" function int tvm_dpi_i32_add(
    input int lhs,
    input int rhs
  );

  import "DPI-C" function int tvm_dpi_model_reset();

  import "DPI-C" function int tvm_dpi_model_load(
    input string reference_file
  );

  import "DPI-C" function int tvm_dpi_model_set_npu_output(
    input int index,
    input int value
  );

  import "DPI-C" function int tvm_dpi_model_run();

  import "DPI-C" function int tvm_dpi_model_kind();

  import "DPI-C" function int tvm_dpi_model_reference_bytes();

  import "DPI-C" function int tvm_dpi_model_get_output(input int index);

  import "DPI-C" function int tvm_dpi_model_output_count();

  import "DPI-C" function int tvm_dpi_model_last_error();

  import "DPI-C" function int tvm_dpi_model_cnn_source_validated();
endpackage
